"""
WebConsole served via the CLI utility.

CLI daemon design ; rationale and trade-offs
=============================================

Goal
----
A single entry-point, ``webconsole``, with one sub-command per action,
all of which behave naturally from any interactive terminal:
  - ``webconsole start``: one instance per terminal
    (a second start from the same tab is refused)
  - different terminals may each run their own instance, on different ports
  - two terminals may NOT share the same port (the port is a unique resource)
  - closing the terminal automatically terminates the instance it owns
  - ``webconsole shutdown`` only affects the instance owned by the calling terminal
  - ``webconsole status`` reports on the instance owned by the calling terminal
  - ``webconsole config`` action resolves and prints the effective executor
    configuration

Each action provides its own ``--help`` documentation.


Daemon strategy ; why single-fork with parent-death monitor, not double-fork
-----------------------------------------------------------------------------
The classic Unix daemon pattern uses a double-fork + ``os.setsid()`` to create a
new session with no controlling terminal. ``os.setsid()`` is precisely what
makes the process immune to SIGHUP. When the terminal closes, the kernel sends
SIGHUP to every process in the session, but a process that called ``os.setsid()``
has left the original session and will never receive it.

A single-fork keeping the child in the original session was tried, with a SIGHUP
handler. However SIGHUP on terminal closure is only delivered to the *foreground*
process group ; a background child after fork never receives it.

The current approach uses a single fork and a lightweight monitor thread.
The shell PID is captured via ``os.getppid()`` *before* forking. This is
critical: after the fork the parent (entry-point script) exits immediately, so
``os.getppid()`` in the child would return 1 (init) from the very first poll,
triggering instant shutdown. The child inherits the captured shell PID and the
monitor thread calls ``os.kill(shell_pid, 0)`` every 2 seconds ; a no-op that
merely checks the process is still alive. When the terminal closes and the shell
dies, that call raises ``ProcessLookupError``; the monitor calls
``webconsole_shutdown()`` and exits.


Terminal identity ; why pts device, not session/pgrp/ppid
----------------------------------------------------------
Several approaches were tried for keying the pid file to the terminal:

  - ``os.getsid(0)`` (session ID): under WSL and many Linux terminal emulators,
    all tabs of the same application share a session. Useless for per-tab identity.

  - ``os.getpgrp()`` (process group): each command invocation spawns in its own
    process group. Two successive ``webconsole start`` calls from the same tab
    produce different pgrp values => different pid files => singleton guard never
    fires. Does not work.

  - ``os.getppid()`` (parent PID, i.e. the shell): stable within a tab and distinct
    across tabs in most cases, but not guaranteed cross-platform ; a terminal
    multiplexer or init-style launcher may share a parent across tabs.

  - ``os.ttyname(fd)`` on the pts device: the pts (pseudo-terminal slave) node,
    e.g. ``/dev/pts/3``, is allocated by the kernel per open terminal tab and is
    guaranteed unique across all tabs on Linux, WSL, and macOS. It is the only
    identifier that is both stable within a tab and distinct across tabs on all
    platforms.

    Caveat: entry-point scripts launched by pip/setuptools redirect ``sys.stdin``,
    so ``os.ttyname(sys.stdin.fileno())`` raises ``OSError``. ``sys.stdout`` and
    ``sys.stderr`` remain connected to the terminal. The implementation therefore
    tries stdout first, then stderr, then stdin, and falls back to ``os.getppid()``
    only if all three are redirected (e.g. fully non-interactive invocation).


Port availability ; why no port-scoped pid file
------------------------------------------------
An earlier revision maintained a second pid file keyed on the port to prevent two
terminals from starting on the same port. This is unnecessary: ``acquire_server_lock``
inside ``_webconsole_start`` attempts to bind the port and fails immediately if
anything (another webconsole instance or any other process) already holds it.
The CLI layer adds an explicit ``connect_ex`` probe ahead of the start attempt so
the error message is printed to the terminal before the logger is active.  Two
pid files tracking the same fact would be redundant and error-prone.


Pid file format
---------------
Each pid file contains a single line: ``{pid}:{port}``.
This lets the ``shutdown`` and ``status`` actions recover both the PID to signal
and the port to report in the confirmation message, without needing a separate
lookup.
"""

import argparse
import atexit
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from typing import Any

from ...__version__ import __version__
from ...utils.s3_utils import S3TextStream, is_s3_path
from ..config import WEBCONSOLE_CONFIG_ENTRIES, Config


def _pid_file():
    for fd in (sys.stdout.fileno(), sys.stderr.fileno(), sys.stdin.fileno()):
        try:
            tty = os.ttyname(fd).replace("/", "_")
            return f"/tmp/webconsole{tty}.pid"
        except OSError:
            pass
    return f"/tmp/webconsole_{os.getppid()}.pid"


def _daemon_log_target(port):
    """Daemon stdout/stderr target (local path or S3 URI).

    Sits alongside ``server.log`` and ``access.log`` under the existing
    web-server logs root.
    """
    return f"{Config.get_web_server_logs_root()}daemon_{port}.log"


def _daemonize(port):
    """Fork into background and monitor the shell for terminal closure.

    The shell PID is captured before forking. After the fork, the parent
    (entry-point script) exits immediately ; so inside the child,
    os.getppid() would return 1 (init), not the shell. Capturing it
    beforehand gives the child a stable reference to the shell process.

    A background thread polls os.kill(shell_pid, 0) every two seconds.
    That call does nothing but raises ProcessLookupError when the process
    no longer exists. When the shell dies (terminal closed), the monitor
    catches that error and triggers a clean shutdown.
    """
    from . import main as _main

    # Capture the shell PID before forking ; after the fork the parent
    # (entry-point script) exits immediately, so os.getppid() in the
    # child would change at once. We watch the shell instead.
    shell_pid = os.getppid()

    pid = os.fork()
    if pid > 0:
        sys.exit(0)

    pid_file = _pid_file()
    with open(pid_file, "w") as f:
        f.write(f"{os.getpid()}:{port}")

    atexit.register(lambda: os.unlink(pid_file) if os.path.exists(pid_file) else None)

    # Monitor parent death: when the shell exits (terminal closed),
    # shell_pid disappears ; kill(shell_pid, 0) raises ProcessLookupError.
    def _watch_parent():
        while True:
            time.sleep(2)
            try:
                os.kill(shell_pid, 0)
            except ProcessLookupError:
                _main.webconsole_shutdown()
                os._exit(0)

    threading.Thread(target=_watch_parent, daemon=True).start()

    # stdin to /dev/null ; stdout/stderr to the daemon log (local file or S3).
    log_target = _daemon_log_target(port)
    print(log_target)
    sys.stdout.flush()
    sys.stderr.flush()
    daemon_log = (
        S3TextStream(log_target) if is_s3_path(log_target) else open(log_target, "a", buffering=1)
    )
    with open(os.devnull) as f:
        os.dup2(f.fileno(), sys.stdin.fileno())
    sys.stdout = daemon_log
    sys.stderr = daemon_log

    try:
        _main.webconsole_start(port=port)
    except Exception:
        traceback.print_exc()
        daemon_log.flush()
        os._exit(1)

    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        _main.webconsole_shutdown()


################################################################
#              WebConsole configuration entries                #
################################################################
# The WebConsole has no dedicated config file ; its configuration is
# entirely environment-driven (see dag_engine.config.Config).


def _config_report() -> list[dict]:
    """Resolve every WebConsole configuration entry.

    Each entry dict holds the RP_* environment variable name, its source
    ('env' when set in the environment, 'default' otherwise), the resolved
    value and a short description.

    Resolution errors (e.g. NotSupportedError when RP_ASSETS_CACHE is an
    S3 URI with no explicit RP_METADATASTORE_URL, or FileNotFoundError for
    a ``sqlite:///`` parent directory that does not exist) are captured in
    an 'error' key, not raised, so a single bad entry does not hide the
    others.
    """
    report = []
    for env_name, getter, description in WEBCONSOLE_CONFIG_ENTRIES:
        entry: dict[str, Any] = {
            "name": env_name,
            "source": "env" if os.environ.get(env_name) is not None else "default",
            "description": description,
        }
        try:
            entry["value"] = getter()
        except Exception as e:
            entry["value"] = None
            entry["error"] = f"{type(e).__name__}: {e}"
        report.append(entry)
    return report


def _print_config_report(report: list[dict]) -> None:
    """Print a configuration report as aligned plain-text entries."""
    name_width = max(len(entry["name"]) for entry in report)
    for entry in report:
        if entry.get("error") is not None:
            value_str = f"<unavailable ; {entry['error']}>"
        else:
            value_str = entry["value"]
        print(f"{entry['name']:<{name_width}}  [{entry['source']}]  {value_str}")
        print(f"{'':<{name_width}}    {entry['description']}")


def make_parser() -> argparse.ArgumentParser:
    """Build the ``webconsole`` argument parser.

    One sub-parser per action, each with its own ``--help`` documentation.
    """
    import textwrap

    parser = argparse.ArgumentParser(
        prog="webconsole",
        description=(
            "Manage the retrain-pipelines WebConsole server and its configuration.\n"
            "\n"
            "Usage:\n"
            "  webconsole start [--port N] [--foreground]\n"
            "  webconsole shutdown\n"
            "  webconsole status\n"
            "  webconsole config [NAME] [--json]\n"
            "\n"
            "Each action provides its own '--help' documentation.\n"
            "For example:\n"
            "  webconsole start --help\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"retrain-pipelines {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="action",
        required=True,
        metavar="{start,shutdown,status,config}",
    )

    start_parser = subparsers.add_parser(
        "start",
        help="start the WebConsole server.",
        description=(
            "Start the retrain-pipelines WebConsole server.\n"
            "\n"
            "Daemonizes by default ; the server runs in the background until "
            "the terminal/notebook is closed or 'webconsole shutdown' is called.\n"
            "Use --foreground to run in the foreground (CLI only).\n"
            "\n"
            "Usage:\n"
            "  webconsole start\n"
            "  webconsole start --port 5002\n"
            "  webconsole start --foreground\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    start_parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=None,
        help="port to bind the server to " + "(default: RP_WEB_SERVER_PORT env var, else 5001).",
    )
    start_parser.add_argument(
        "-f",
        "--foreground",
        dest="foreground",
        action="store_true",
        help="Run in foreground (persistent, not a daemon ; CLI only)",
    )

    subparsers.add_parser(
        "shutdown",
        help="shut down the WebConsole instance started from this terminal.",
        description=(
            "Shut down the WebConsole instance started from this terminal.\n"
            "\n"
            "Usage:\n"
            "  webconsole shutdown\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers.add_parser(
        "status",
        help="report on the WebConsole instance owned by this terminal.",
        description=(
            "Report on the WebConsole instance owned by this terminal.\n"
            "\n"
            "Reads the terminal's pid file and probes the reported port.\n"
            "\n"
            "Usage:\n"
            "  webconsole status\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # bullet list generated from WEBCONSOLE_CONFIG_ENTRIES
    # (single source of truth)
    config_bullets = "\n".join(
        textwrap.fill(
            f"- {env_name} : {entry_description}",
            width=76,
            initial_indent="  ",
            subsequent_indent="    ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        for env_name, _getter, entry_description in WEBCONSOLE_CONFIG_ENTRIES
    )

    config_parser = subparsers.add_parser(
        "config",
        help="print the effective WebConsole configuration.",
        description=(
            "Print the effective WebConsole configuration.\n"
            "\n"
            "Each entry shows the RP_* environment variable name, its source "
            "('env' when set in the environment, 'default' otherwise) and the "
            "resolved value.\n"
            "\n"
            "Usage:\n"
            "  webconsole config\n"
            "  webconsole config RP_METADATASTORE_URL\n"
            "  webconsole config --json\n"
            "\n"
            "Configuration entries :\n"
            f"{config_bullets}\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    config_parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="optional RP_* environment variable name ; " + "prints that single entry only.",
    )
    config_parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="output the configuration as JSON.",
    )

    return parser


def run_action(args, ns: dict | None = None) -> None:
    """Dispatch parsed args to the matching WebConsole operation.

    ns is the notebook namespace when invoked from the ``%%webconsole``
    cell magic ; the start, shutdown and status operations then act on
    the in-process WebConsole instead of the terminal-owned daemon.
    The ``config`` operation is environment-driven and identical in both.

    Parameters
    ----------
    args : argparse.Namespace
        parsed arguments, as returned by make_parser().parse_args().
    ns : dict, optional
        notebook namespace (IPython user_ns) ; None when called from
        the ``webconsole`` CLI entry-point.
    """
    if args.action == "start":
        # local import : web_console.main pulls in uvicorn and FastHTML ;
        # keep them out of this module's import-time dependencies
        from . import main as _main

        if ns is not None:
            # notebook context : the server lives in the kernel process ;
            # the terminal-owned pid file / daemon machinery does not apply
            # (--foreground is a no-op there)
            _main.webconsole_start(port=args.port)
            return

        port = args.port or Config.get_web_server_port()

        pid_file = _pid_file()
        if os.path.exists(pid_file):
            with open(pid_file) as f:
                existing_pid, existing_port = f.read().strip().split(":")
            try:
                os.kill(int(existing_pid), 0)
                print(
                    f"\N{CROSS MARK} An instance of the WebConsole is already "
                    f"running on this terminal (on port {existing_port})."
                )
                return
            except ProcessLookupError:
                os.unlink(pid_file)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
            _s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if _s.connect_ex(("127.0.0.1", port)) == 0:
                print(
                    f"\N{CROSS MARK} Can't start a WebConsole instance on port "
                    f"{port}, it is not available."
                )
                return

        if args.foreground:
            with open(pid_file, "w") as f:
                f.write(f"{os.getpid()}:{port}")
            atexit.register(lambda: os.unlink(pid_file) if os.path.exists(pid_file) else None)
            _main.webconsole_start(port=port)
            print(f"\N{WHITE HEAVY CHECK MARK} WebConsole successfully started on port {port}.")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                _main.webconsole_shutdown()
        else:
            print(f"\N{WHITE HEAVY CHECK MARK} WebConsole successfully started on port {port}.")
            print(f"   daemon logs: {_daemon_log_target(port)}")
            _daemonize(port)
        return

    if args.action == "shutdown":
        if ns is not None:
            # notebook context : shut down the in-process server
            from . import main as _main

            _main.webconsole_shutdown()
            return

        pid_file = _pid_file()

        if not os.path.exists(pid_file):
            print("\N{WARNING SIGN} No WebConsole instance running from this terminal.")
            return

        with open(pid_file) as f:
            pid, port = f.read().strip().split(":")

        try:
            os.kill(int(pid), signal.SIGTERM)
            print(f"\N{WHITE HEAVY CHECK MARK} WebConsole on port {port} is down.")
        except ProcessLookupError:
            print(f"\N{WARNING SIGN} No process found for pid={pid}")

        try:
            os.unlink(pid_file)
        except FileNotFoundError:
            pass
        return

    if args.action == "status":
        if ns is not None:
            # notebook context : report on the in-process server
            from . import main as _main

            if _main._process_has_server:
                print(
                    "\N{WHITE HEAVY CHECK MARK} WebConsole running in this kernel "
                    + f"on port {_main._running_port}."
                )
            else:
                print("\N{WARNING SIGN} No WebConsole running in this kernel.")
            return

        pid_file = _pid_file()

        if not os.path.exists(pid_file):
            print("\N{WARNING SIGN} No WebConsole instance running from this terminal.")
            return

        with open(pid_file) as f:
            pid, port = f.read().strip().split(":")

        try:
            os.kill(int(pid), 0)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
                serving = _s.connect_ex(("127.0.0.1", int(port))) == 0
            print(
                "\N{WHITE HEAVY CHECK MARK} WebConsole running on this terminal "
                + f"(pid={pid}, port={port}"
                + (", serving)." if serving else ", port not reachable yet).")
            )
        except ProcessLookupError:
            print(
                "\N{WARNING SIGN} Stale WebConsole pid file on this terminal "
                + f"(pid={pid} not found) ; run 'webconsole shutdown' to clean it up."
            )
        return

    if args.action == "config":
        report = _config_report()
        if args.name is not None:
            valid_names = [entry["name"] for entry in report]
            report = [entry for entry in report if entry["name"] == args.name]
            if not report:
                print(
                    f"\N{CROSS MARK} Unknown configuration entry: {args.name}. "
                    + f"Valid entries: {', '.join(valid_names)}."
                )
                return
        if args.json_output:
            print(json.dumps(report, indent=2))
        else:
            _print_config_report(report)
        return


def cli_utility() -> None:
    """Entry-point for the ``webconsole`` console script."""
    args = make_parser().parse_args(sys.argv[1:])
    run_action(args, ns=None)
