"""
Unit tests for retrain_pipelines.dag_engine.web_console.main_cli_utility.

Only OS-level primitives that must not execute for real are mocked:
os.fork, os.kill, os.ttyname, os.dup2, os._exit, sys.exit,
socket binding, threading.Thread and time.sleep. sys.argv is assigned
directly (with autouse snapshot/restore) rather than patched. The
webconsole_start / webconsole_shutdown entry points imported from main
are exercised as real code, with their server-acquisition path
neutralised at the socket layer (bind failure) so no real uvicorn server
is ever launched. File I/O is exercised against tmp_path where the test
itself controls the pid file.
"""

import os
import signal
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

import retrain_pipelines.dag_engine.web_console.main as main
import retrain_pipelines.dag_engine.web_console.main_cli_utility as cli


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
# webconsole_start_cli
# ---------------------------------------------------------------------------


class TestWebconsoleStartCli:
    def test_daemonizes_by_default(self, tmp_path):
        sys.argv = ["webconsole_start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock()),
            patch.object(cli, "_daemonize") as mock_daemon,
        ):
            cli.webconsole_start_cli()
        mock_daemon.assert_called_once_with(8000)

    def test_foreground_skips_daemonize_and_calls_start(self, tmp_path):
        """The foreground branch writes the pid file, then runs the real
        webconsole_start (gracefully neutralised at the socket bind layer)
        and enters the keepalive loop."""
        sys.argv = ["webconsole_start", "--foreground", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock(bind_exc=OSError)),
            patch("time.sleep", side_effect=KeyboardInterrupt),
        ):
            cli.webconsole_start_cli()

        # pid file is written in the foreground branch before webconsole_start
        assert os.path.exists(pid_path)

    def test_refuses_duplicate_instance_same_terminal(self, tmp_path, capsys):
        sys.argv = ["webconsole_start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write(f"{os.getpid()}:8000")  # current process => kill(pid, 0) succeeds

        with patch.object(cli, "_pid_file", return_value=pid_path):
            cli.webconsole_start_cli()

        assert "already" in capsys.readouterr().out.lower()

    def test_removes_stale_pid_file_and_proceeds(self, tmp_path):
        sys.argv = ["webconsole_start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")  # dead process

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock()),
            patch.object(cli, "_daemonize"),
        ):
            cli.webconsole_start_cli()

        assert not os.path.exists(pid_path)

    def test_refuses_when_port_in_use(self, tmp_path, capsys):
        """port check fires on the port."""
        sys.argv = ["webconsole_start", "-p", "8000"]
        pid_path = str(tmp_path / "webconsole.pid")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("socket.socket", return_value=_socket_mock(connect_ex_result=0)),
        ):
            cli.webconsole_start_cli()

        assert "not available" in capsys.readouterr().out.lower()


# ---------------------------------------------------------------------------
# webconsole_shutdown_cli
# ---------------------------------------------------------------------------


class TestWebconsoleShutdownCli:
    def test_warns_when_no_pid_file(self, tmp_path, capsys):
        sys.argv = ["webconsole_shutdown"]
        with patch.object(
            cli, "_pid_file", return_value=str(tmp_path / "no_such_file.pid")
        ):
            cli.webconsole_shutdown_cli()
        assert "no webconsole" in capsys.readouterr().out.lower()

    def test_sends_sigterm_to_correct_pid(self, tmp_path):
        sys.argv = ["webconsole_shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("1234:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill") as mock_kill,
        ):
            cli.webconsole_shutdown_cli()

        mock_kill.assert_called_once_with(1234, signal.SIGTERM)

    def test_removes_pid_file_after_sigterm(self, tmp_path):
        sys.argv = ["webconsole_shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("1234:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill"),
        ):
            cli.webconsole_shutdown_cli()

        assert not os.path.exists(pid_path)

    def test_warns_when_process_not_found(self, tmp_path, capsys):
        sys.argv = ["webconsole_shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill", side_effect=ProcessLookupError),
        ):
            cli.webconsole_shutdown_cli()

        assert "no process" in capsys.readouterr().out.lower()

    def test_removes_pid_file_even_when_process_not_found(self, tmp_path):
        sys.argv = ["webconsole_shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("99999:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill", side_effect=ProcessLookupError),
        ):
            cli.webconsole_shutdown_cli()

        assert not os.path.exists(pid_path)

    def test_tolerates_pid_file_already_gone_at_unlink(self, tmp_path):
        """FileNotFoundError during os.unlink is swallowed silently."""
        sys.argv = ["webconsole_shutdown"]
        pid_path = str(tmp_path / "webconsole.pid")
        with open(pid_path, "w") as f:
            f.write("1234:8000")

        with (
            patch.object(cli, "_pid_file", return_value=pid_path),
            patch("os.kill"),
            patch("os.unlink", side_effect=FileNotFoundError),
        ):
            # Must not raise
            cli.webconsole_shutdown_cli()
