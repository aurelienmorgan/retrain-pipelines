"""
Unit tests for retrain_pipelines.dag_engine.web_console.main_cli_utility.

All action tests drive the real ``cli_utility`` entry point : sys.argv is
assigned directly (with autouse snapshot/restore) rather than patched,
parsed by the real argparse parser and dispatched through run_action.
Only OS-level primitives that must not execute for real are mocked:
os.fork, os.kill, os.ttyname, os.dup2, os.unlink, os._exit, sys.exit,
socket binding, threading.Thread and time.sleep. The
webconsole_start / webconsole_shutdown entry points imported from main
are exercised as real code, with their server-acquisition path
neutralised at the socket layer (bind failure) so no real uvicorn server
is ever launched. File I/O is exercised against tmp_path where the test
itself controls the pid file : the module's own ``_pid_file`` seam is
redirected there, and ``_daemonize`` is neutralised in the start-action
tests so no real fork happens in the test process (the daemonize flow
itself is exercised for real by TestDaemonize, with only os.fork mocked).

The notebook-context branches (run_action with a non-None ns, which the
entry point never produces) are driven through run_action directly, with
main module state arranged in place (same technique as
_prime_fake_server) and their log output captured via the dag_engine
subtree's capture_log fixture. The config resolution-error path is
triggered through the dag_engine subtree's storage fixtures : the
``assets_cache`` fixture (parametrized local / S3 MinIO) provides the
real RP_ASSETS_CACHE value, and its S3 param paired with no
RP_METADATASTORE_URL is the documented resolution-error trigger.
"""

import json
import logging
import os
import signal
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

import retrain_pipelines.dag_engine.web_console.main as main
import retrain_pipelines.dag_engine.web_console.main_cli_utility as cli
from retrain_pipelines.dag_engine.config import WEBCONSOLE_CONFIG_ENTRIES


@pytest.fixture(autouse=True)
def restore_sys_argv():
    """Snapshot and restore sys.argv around each test.

    CLI entry-points read sys.argv directly via argparse; tests assign
    the desired argv before invoking the CLI. This fixture guarantees
    no leakage of argv state across the suite.
    """
    original = sys.argv
    yield
    sys.argv = original


@pytest.fixture
def patch_stdio_fileno():
    """Patch sys.std{out,err,in}.fileno() to return stable fd integers.

    pytest redirects stdin to DontReadFromInput whose fileno() raises
    UnsupportedOperation. The source calls all three fileno()s to build
    the fd list for os.ttyname; patch them to return the conventional
    values (1, 2, 0) so the source can proceed normally.
    """
    with (
        patch.object(sys.stdout, "fileno", return_value=1),
        patch.object(sys.stderr, "fileno", return_value=2),
        patch.object(sys.stdin, "fileno", return_value=0),
    ):
        yield


@pytest.fixture
def restore_stdio():
    """Snapshot and restore the process std streams around a test.

    The daemonize child branch rebinds sys.stdout and sys.stderr to the
    daemon log stream as a real side-effect of the code under test;
    leaking that rebound state would silently divert all subsequent
    test-session output away from pytest.
    """
    saved_stdout, saved_stderr = sys.stdout, sys.stderr
    yield
    sys.stdout, sys.stderr = saved_stdout, saved_stderr


def _socket_mock(*, bind_exc=None, connect_ex_result=1):
    """Return a context-manager-compatible socket mock.

    ``connect_ex_result`` is what ``connect_ex`` returns: 0 means the
    port is occupied, any other value means it is free. When ``bind_exc``
    is given, ``bind`` raises it; this drives the ``acquire_server_lock``
    failure path without binding any real host socket.
    """
    sock = MagicMock()
    sock.__enter__ = lambda s: s
    sock.__exit__ = MagicMock(return_value=False)
    sock.connect_ex.return_value = connect_ex_result
    if bind_exc is not None:
        sock.bind.side_effect = bind_exc
    return sock


def _prime_fake_server():
    """Install a fake running server in main so real shutdown has work to do.

    Returns the fake so assertions can inspect exit-flag mutation.
    """
    fake = MagicMock(should_exit=False, force_exit=False)
    main._server = fake
    main._shutdown_event = threading.Event()
    main._shutdown_event.set()
    return fake


# ---------------------------------------------------------------------------
# _pid_file
# ---------------------------------------------------------------------------


class TestPidFile:
    def test_uses_tty_from_stdout(self, patch_stdio_fileno):
        with patch("os.ttyname", return_value="/dev/pts/3"):
            result = cli._pid_file()
        assert result == "/tmp/webconsole_dev_pts_3.pid"

    def test_falls_back_to_stderr_when_stdout_raises(self, patch_stdio_fileno):
        call_count = [0]

        def _ttyname(fd):
            call_count[0] += 1
            if call_count[0] == 1:
                raise OSError
            return "/dev/pts/5"

        with patch("os.ttyname", side_effect=_ttyname):
            result = cli._pid_file()
        assert result == "/tmp/webconsole_dev_pts_5.pid"

    def test_falls_back_to_ppid_when_all_fds_raise(self, patch_stdio_fileno):
        with (
            patch("os.ttyname", side_effect=OSError),
            patch("os.getppid", return_value=42),
        ):
            result = cli._pid_file()
        assert result == "/tmp/webconsole_42.pid"

    def test_slashes_replaced_with_underscores(self, patch_stdio_fileno):
        with patch("os.ttyname", return_value="/dev/pts/99"):
            result = cli._pid_file()
        assert "/" not in result[len("/tmp/") :]


# ---------------------------------------------------------------------------
# _daemonize
# ---------------------------------------------------------------------------


class TestDaemonize:
    def test_parent_branch_calls_sys_exit_0(self):
        """fork() > 0 → parent exits immediately."""
        with (
            patch("os.fork", return_value=99),
            patch("sys.exit", side_effect=SystemExit(0)) as mock_exit,
        ):
            with pytest.raises(SystemExit):
                cli._daemonize(port=8000)
        mock_exit.assert_called_once_with(0)

    def test_child_writes_pid_and_port_to_pid_file(
        self, tmp_path, patch_stdio_fileno, restore_stdio
    ):
        pid_path = str(tmp_path / "webconsole.pid")

        with (
            patch("os.fork", return_value=0),
            patch("threading.Thread") as mock_thread,
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.getppid", return_value=999),
            patch("os.dup2"),
            patch("os.devnull", "/dev/null"),
            patch("time.sleep", side_effect=SystemExit),
            patch("socket.socket", return_value=_socket_mock(bind_exc=OSError)),
        ):
            cli._daemonize(port=8000)

        content = open(pid_path).read().strip()
        pid, port = content.split(":")
        assert int(pid) == os.getpid()
        assert port == "8000"
        mock_thread.assert_called_once()

    def test_child_redirects_stdin_to_devnull_and_rebinds_stdio_to_daemon_log(
        self, tmp_path, patch_stdio_fileno, restore_stdio
    ):
        """Only stdin is fd-redirected onto /dev/null.

        stdout and stderr are rebound to the daemon log stream by
        assignment, not duplicated onto fds 1 and 2.
        """
        pid_path = str(tmp_path / "webconsole.pid")
        saved_stdout = sys.stdout
        dup2_targets = []

        with (
            patch("os.fork", return_value=0),
            patch("threading.Thread"),
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.getppid", return_value=999),
            patch("os.dup2", side_effect=lambda src, dst: dup2_targets.append(dst)),
            patch("os.devnull", "/dev/null"),
            patch("time.sleep", side_effect=SystemExit),
            patch("socket.socket", return_value=_socket_mock(bind_exc=OSError)),
        ):
            cli._daemonize(port=8000)

        # stdin (fd 0) is detached from the tty onto /dev/null
        assert dup2_targets == [0]
        # stdout and stderr are rebound to the same daemon log stream
        assert sys.stdout is sys.stderr
        assert sys.stdout is not saved_stdout

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_child_calls_shutdown_on_interrupt_or_exit(
        self, interrupt, tmp_path, patch_stdio_fileno, restore_stdio
    ):
        """Both exceptions in the post-start loop route through webconsole_shutdown.

        The real webconsole_shutdown runs against a primed fake server,
        so the exit-flag mutation and server-reference clearing are the
        observable side effects.
        """
        pid_path = str(tmp_path / "webconsole.pid")
        fake_server = _prime_fake_server()

        with (
            patch("os.fork", return_value=0),
            patch("threading.Thread"),
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.getppid", return_value=999),
            patch("os.dup2"),
            patch("os.devnull", "/dev/null"),
            patch("time.sleep", side_effect=interrupt),
            patch("socket.socket", return_value=_socket_mock(bind_exc=OSError)),
        ):
            cli._daemonize(port=8000)

        assert fake_server.should_exit is True
        assert fake_server.force_exit is True
        assert main._server is None

    def test_child_exits_nonzero_after_start_failure(
        self, tmp_path, patch_stdio_fileno, restore_stdio
    ):
        """A genuine Exception from webconsole_start triggers the crash path:
        traceback is printed, the daemon log is flushed and the child exits 1.
        SystemExit and KeyboardInterrupt bypass this handler by design."""
        pid_path = str(tmp_path / "webconsole.pid")

        with (
            patch("os.fork", return_value=0),
            patch("threading.Thread"),
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.getppid", return_value=999),
            patch("os.dup2"),
            patch("os.devnull", "/dev/null"),
            patch(
                "time.sleep",
                side_effect=AssertionError("time.sleep should not be reached"),
            ),
            patch(
                "socket.socket",
                return_value=_socket_mock(bind_exc=RuntimeError("boom")),
            ),
            patch("os._exit", side_effect=SystemExit) as mock_exit,
        ):
            with pytest.raises(SystemExit):
                cli._daemonize(port=8000)

        mock_exit.assert_called_once_with(1)

    def test_watch_parent_calls_shutdown_and_exit_when_shell_dies(
        self, tmp_path, patch_stdio_fileno, restore_stdio
    ):
        """_watch_parent triggers shutdown when shell_pid vanishes."""
        pid_path = str(tmp_path / "webconsole.pid")
        captured_target = []

        def _capture_thread(**kwargs):
            captured_target.append(kwargs.get("target"))
            m = MagicMock()
            m.start = MagicMock()
            return m

        with (
            patch("os.fork", return_value=0),
            patch("threading.Thread", side_effect=_capture_thread),
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.getppid", return_value=999),
            patch("os.dup2"),
            patch("os.devnull", "/dev/null"),
            patch("time.sleep", side_effect=SystemExit),
            patch("socket.socket", return_value=_socket_mock(bind_exc=OSError)),
        ):
            cli._daemonize(port=8000)

        assert captured_target, "Thread was not created"
        watch_fn = captured_target[0]

        # Run _watch_parent directly; sleep(2) returns, kill raises → shutdown + _exit.
        # os._exit must itself raise to break the while True loop (a no-op mock loops
        # forever since the real os._exit would have terminated the process).
        with (
            patch("time.sleep"),
            patch("os.kill", side_effect=ProcessLookupError),
            patch("os._exit", side_effect=SystemExit) as mock_exit2,
        ):
            with pytest.raises(SystemExit):
                watch_fn()

        mock_exit2.assert_called_once_with(0)


# ---------------------------------------------------------------------------
# start action (run_action dispatch, driven through cli_utility)
# ---------------------------------------------------------------------------


class TestStartAction:
    def test_daemonizes_by_default(self, tmp_path):
        sys.argv = ["webconsole", "start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock()),
            patch.object(cli, "_daemonize") as mock_daemon,
        ):
            cli.cli_utility()
        mock_daemon.assert_called_once_with(8000)

    def test_foreground_skips_daemonize_and_calls_start(self, tmp_path):
        """The foreground branch writes the pid file, then runs the real
        webconsole_start (gracefully neutralised at the socket bind layer)
        and enters the keepalive loop."""
        sys.argv = ["webconsole", "start", "--foreground", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock(bind_exc=OSError)),
            patch("time.sleep", side_effect=KeyboardInterrupt),
        ):
            cli.cli_utility()

        # pid file is written in the foreground branch before webconsole_start
        assert os.path.exists(pid_path)

    def test_refuses_duplicate_instance_same_terminal(self, tmp_path, capsys):
        sys.argv = ["webconsole", "start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write(f"{os.getpid()}:8000")  # current process => kill(pid, 0) succeeds

        with patch.object(cli, "_pid_file", return_value=pid_path):
            cli.cli_utility()

        assert "already" in capsys.readouterr().out.lower()

    def test_removes_stale_pid_file_and_proceeds(self, tmp_path):
        sys.argv = ["webconsole", "start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")  # dead process

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock()),
            patch.object(cli, "_daemonize"),
        ):
            cli.cli_utility()

        assert not os.path.exists(pid_path)

    def test_refuses_when_port_in_use(self, tmp_path, capsys):
        """port check fires on the port."""
        sys.argv = ["webconsole", "start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock(connect_ex_result=0)),
        ):
            cli.cli_utility()

        assert "not available" in capsys.readouterr().out.lower()

    def test_notebook_context_starts_in_process_server(self, capture_log):
        """The notebook branch (ns is not None) forwards the start to the
        in-process server and never touches the pid file / daemon machinery.

        The real webconsole_start is exercised ; priming a running server
        in main (same technique as _prime_fake_server) makes the singleton
        guard fire, so the observable effect is its error log naming both
        the port already in use and the requested one, and no socket is
        ever bound.
        """
        args = cli.make_parser().parse_args(["start", "-p", "8000"])
        main._process_has_server = True
        main._running_port = 9999
        with capture_log("", level=logging.WARNING) as captured:
            cli.run_action(args, ns={})
        assert "already running" in captured.getvalue()
        assert "on port 9999 in this process" in captured.getvalue()
        assert "on port 8000" in captured.getvalue()


# ---------------------------------------------------------------------------
# shutdown action (run_action dispatch, driven through cli_utility)
# ---------------------------------------------------------------------------


class TestShutdownAction:
    def test_warns_when_no_pid_file(self, tmp_path, capsys):
        sys.argv = ["webconsole", "shutdown"]
        with patch.object(
            cli, "_pid_file", return_value=str(tmp_path / "no_such_file.pid")
        ):
            cli.cli_utility()
        assert "no webconsole" in capsys.readouterr().out.lower()

    def test_sends_sigterm_to_correct_pid(self, tmp_path):
        sys.argv = ["webconsole", "shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("1234:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill") as mock_kill,
        ):
            cli.cli_utility()

        mock_kill.assert_called_once_with(1234, signal.SIGTERM)

    def test_removes_pid_file_after_sigterm(self, tmp_path):
        sys.argv = ["webconsole", "shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("1234:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill"),
        ):
            cli.cli_utility()

        assert not os.path.exists(pid_path)

    def test_warns_when_process_not_found(self, tmp_path, capsys):
        sys.argv = ["webconsole", "shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill", side_effect=ProcessLookupError),
        ):
            cli.cli_utility()

        assert "no process" in capsys.readouterr().out.lower()

    def test_removes_pid_file_even_when_process_not_found(self, tmp_path):
        sys.argv = ["webconsole", "shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill", side_effect=ProcessLookupError),
        ):
            cli.cli_utility()

        assert not os.path.exists(pid_path)

    def test_tolerates_pid_file_already_gone_at_unlink(self, tmp_path):
        """FileNotFoundError during os.unlink is swallowed silently."""
        sys.argv = ["webconsole", "shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("1234:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill"),
            patch("os.unlink", side_effect=FileNotFoundError),
        ):
            # Must not raise
            cli.cli_utility()

    def test_notebook_context_shuts_down_in_process_server(self):
        """The notebook branch (ns is not None) shuts down the in-process
        server : the real webconsole_shutdown runs against a primed fake
        server, so the exit-flag mutation and server-reference clearing
        are the observable side effects."""
        args = cli.make_parser().parse_args(["shutdown"])
        fake_server = _prime_fake_server()
        cli.run_action(args, ns={})
        assert fake_server.should_exit is True
        assert fake_server.force_exit is True
        assert main._server is None


# ---------------------------------------------------------------------------
# status action (run_action dispatch, driven through cli_utility)
# ---------------------------------------------------------------------------


class TestStatusAction:
    def test_warns_when_no_pid_file(self, tmp_path, capsys):
        sys.argv = ["webconsole", "status"]
        with patch.object(
            cli, "_pid_file", return_value=str(tmp_path / "no_such_file.pid")
        ):
            cli.cli_utility()
        assert "no webconsole" in capsys.readouterr().out.lower()

    def test_reports_running_instance_as_serving(self, tmp_path, capsys):
        """Live pid plus a reachable port probe.

        os.kill is exercised for real on the test process's own pid,
        which never raises for signal 0.
        """
        sys.argv = ["webconsole", "status"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write(f"{os.getpid()}:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock(connect_ex_result=0)),
        ):
            cli.cli_utility()

        out = capsys.readouterr().out
        assert f"pid={os.getpid()}" in out
        assert "serving" in out

    def test_reports_running_instance_port_not_reachable_yet(self, tmp_path, capsys):
        """Live pid but the port probe fails : covers the branch reporting
        that the server thread may still be binding its port."""
        sys.argv = ["webconsole", "status"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write(f"{os.getpid()}:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock()),
        ):
            cli.cli_utility()

        out = capsys.readouterr().out
        assert f"pid={os.getpid()}" in out
        assert "port not reachable yet" in out

    def test_reports_stale_pid_file(self, tmp_path, capsys):
        """Dead pid in the pid file : os.kill is neutralised so the stale
        branch is deterministic regardless of the host's pid space."""
        sys.argv = ["webconsole", "status"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill", side_effect=ProcessLookupError),
        ):
            cli.cli_utility()

        assert "stale" in capsys.readouterr().out.lower()

    @pytest.mark.parametrize(
        "process_has_server, running_port, expected_fragments",
        [
            (True, 8000, ["running in this kernel", "8000"]),
            (False, None, ["no webconsole running in this kernel"]),
        ],
    )
    def test_notebook_context_reports_on_in_process_server(
        self, process_has_server, running_port, expected_fragments, capsys
    ):
        """The notebook branch (ns is not None) reports on the in-process
        server : main module state is arranged in place (same technique as
        _prime_fake_server) and restored by the web_console conftest.

        Parametrized over both sub-branches of the same dispatch block :
        a server running in the kernel is reported with its port, the
        absence of one falls to the warning branch."""
        args = cli.make_parser().parse_args(["status"])
        main._process_has_server = process_has_server
        main._running_port = running_port
        cli.run_action(args, ns={})
        out = capsys.readouterr().out.lower()
        for fragment in expected_fragments:
            assert fragment in out


# ---------------------------------------------------------------------------
# config action (run_action dispatch, driven through cli_utility)
# ---------------------------------------------------------------------------


class TestConfigAction:
    def test_prints_name_source_value_and_description_per_entry(self, capsys):
        """Plain-text output : one aligned entry (name + [source] + value)
        and one description line per configuration entry."""
        sys.argv = ["webconsole", "config"]
        cli.cli_utility()
        out = capsys.readouterr().out
        for env_name, _getter, description in WEBCONSOLE_CONFIG_ENTRIES:
            assert env_name in out
            assert description in out

    def test_json_output_lists_every_entry(self, capsys):
        sys.argv = ["webconsole", "config", "--json"]
        cli.cli_utility()
        report = json.loads(capsys.readouterr().out)
        assert [entry["name"] for entry in report] == [
            env_name for env_name, _getter, _description in WEBCONSOLE_CONFIG_ENTRIES
        ]
        for entry in report:
            assert entry["source"] in ("env", "default")
            assert "value" in entry

    def test_filters_single_entry(self, capsys):
        """A NAME argument restricts the report to that entry only."""
        target_name = WEBCONSOLE_CONFIG_ENTRIES[0][0]
        sys.argv = ["webconsole", "config", target_name, "--json"]
        cli.cli_utility()
        report = json.loads(capsys.readouterr().out)
        assert [entry["name"] for entry in report] == [target_name]

    def test_unknown_entry_lists_valid_names(self, capsys):
        sys.argv = ["webconsole", "config", "NOT_AN_RP_VAR"]
        cli.cli_utility()
        out = capsys.readouterr().out
        assert "Unknown configuration entry: NOT_AN_RP_VAR" in out
        for env_name, _getter, _description in WEBCONSOLE_CONFIG_ENTRIES:
            assert env_name in out

    def test_resolution_error_captured_and_rendered_unavailable(
        self, assets_cache, monkeypatch, capsys
    ):
        """An entry whose getter raises has the error captured in an
        'error' key (value forced to None), not propagated, and renders
        as '<unavailable ; ...>' in plain-text output instead of a value.

        Runs against the dag_engine storage fixture ``assets_cache``
        (parametrized local / S3 MinIO), which routes RP_ASSETS_CACHE to
        a real backend instead of a hand-set value. With no explicit
        RP_METADATASTORE_URL, an S3 assets cache is the documented
        real-code trigger for a resolution error ; the local cache
        resolves cleanly. The absence of RP_METADATASTORE_URL is the
        other half of that documented trigger and no fixture expresses
        the absence of an environment variable, so it is pinned with
        monkeypatch.delenv. Both output modes are asserted against the
        same S3 arrangement since they consume the very same captured
        error.
        """
        monkeypatch.delenv("RP_METADATASTORE_URL", raising=False)

        sys.argv = ["webconsole", "config", "--json"]
        cli.cli_utility()
        report = json.loads(capsys.readouterr().out)

        if assets_cache.startswith("s3://"):
            errored = [entry for entry in report if "error" in entry]
            assert errored, "no configuration entry captured a resolution error"
            for entry in errored:
                assert entry["value"] is None
                assert entry["error"] and ": " in entry["error"]

            sys.argv = ["webconsole", "config"]
            cli.cli_utility()
            assert "<unavailable ; " in capsys.readouterr().out
        else:
            # local backend : the documented trigger does not fire, the
            # assets-cache entry (when exposed by WEBCONSOLE_CONFIG_ENTRIES)
            # resolves to the fixture-provided cache root.
            assert not [
                entry
                for entry in report
                if entry["name"] == "RP_ASSETS_CACHE" and "error" in entry
            ]
            for entry in report:
                if entry["name"] == "RP_ASSETS_CACHE":
                    assert str(assets_cache) in str(entry["value"])
                    assert entry["source"] == "env"
