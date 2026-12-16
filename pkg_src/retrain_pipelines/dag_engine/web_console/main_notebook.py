import logging
import logging.handlers
import os
import re
import sys
import threading
import time
from functools import lru_cache

from IPython.display import HTML, clear_output, display

from ...utils.file_utils import build_path
from ...utils.s3_utils import is_s3_path, parse_s3_uri
from ..config import Config
from .utils.server_logs import S3RotatingLogHandler

logger = logging.getLogger()


# --- WebConsole served inside a Notebook ------------------------------------------------


def _ngrok_start(port: int) -> str | None:
    """Start an ngrok tunnel on *port* and return its public URL.

    Parameters
    ----------
    port : int
        the port on which to open the tunnel.

    Returns
    -------
    str
        tunnel_url, or None on failure
        (missing ``pyngrok`` or
         no ``NGROK_AUTHTOKEN`` provided by user.

    Notes
    -----
    Token resolution order (both Colab and Kaggle):
      1. ``NGROK_AUTHTOKEN`` already in the environment  =>  use it as-is.
      2. Platform secrets store (Colab / Kaggle)  =>  set and use it.
      3. Prompt the user; if left empty, attempt connection anyway so
         ngrok's own error message is shown (``PyngrokNgrokError``).
    """
    try:
        from pyngrok import ngrok
        from pyngrok.exception import PyngrokNgrokError
    except ImportError:
        logger.warning(
            "[white on #9a2bab]"
            " [#c39c1a on black]pyngrok[/] is not installed - "
            "tunnel creation is skipped and the WebConsole "
            "will [bold]not[/] be reachable from your browser. "
            "Run [#c39c1a on black]pip install pyngrok[/] "
            "and restart the kernel to enable it. "
            "[/]"
        )
        return None

    logging.getLogger("pyngrok").setLevel(logging.WARNING)

    if not os.environ.get("NGROK_AUTHTOKEN"):
        env = _notebook_env()
        token = None

        if env == "colab":
            try:
                from google.colab import userdata
                from google.colab.userdata import (
                    SecretNotFoundError,  # type: ignore[import-untyped]
                )

                token = userdata.get("NGROK_AUTHTOKEN")
            except (SecretNotFoundError, Exception):
                pass
        elif env == "kaggle":
            try:
                from kaggle_secrets import UserSecretsClient

                token = UserSecretsClient().get_secret("NGROK_AUTHTOKEN")
            except Exception:
                pass

        if token:
            os.environ["NGROK_AUTHTOKEN"] = token
        else:
            logger.info(
                f"{env.capitalize()} tip: add NGROK_AUTHTOKEN "
                + f"to {env.capitalize()} Secrets "
                + "to skip this prompt on kernel restart."
            )
            token = input("NGROK_AUTHTOKEN (leave empty for more info): ").strip()
            if token:
                os.environ["NGROK_AUTHTOKEN"] = token

    try:
        # pyngrok >= 9 defaults to ngrok v3 Endpoints (HTTPS by default);
        tunnel = ngrok.connect(port)
    except PyngrokNgrokError as e:
        logger.warning(
            "[white on #9a2bab]"
            "[#c39c1a on black]ngrok[/] is a free, "
            "widely-used tunneling tool "
            "that exposes your notebook's network\n"
            + "so the WebConsole is reachable from your browser.\n"
            + "A free account takes ~1 minute to create, "
            "lasts forever, and will serve you\nwell beyond "
            + "[#c39c1a on black]retrain-pipelines[/]."
            "[/]"
        )
        # ngrok_error can be None (e.g. HTTP 400 from the agent API)
        raw = getattr(e, "ngrok_error", None) or str(e)
        try:
            msg = raw.encode("raw_unicode_escape").decode("unicode_escape")
        except (UnicodeError, ValueError):
            msg = raw
        msg = msg.replace("\r", "").strip()
        msg = re.sub(r"(https?://\S+)", r"[#4d0066 on #FFD700 link=\1]\1[/]", msg)
        logger.warning(f"[bold]{msg}[/]")
        return None
    return tunnel.public_url


def _ngrok_stop():
    """Kill all active ngrok tunnels."""
    try:
        from pyngrok import ngrok

        ngrok.kill()
    finally:
        pass


@lru_cache
def _notebook_env():
    """Return 'colab', 'kaggle', or 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    try:
        import google.colab  # noqa: F401

        return "colab"
    except ImportError:
        pass
    return "local"


def _wait_for_server(url, timeout=30, interval=0.25):
    """Poll *url* until a connection succeeds or *timeout* seconds elapse.

    Returns True as soon as the server responds (any HTTP status counts).
    """
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True  # server up, error page is fine
        except Exception:
            pass
        time.sleep(interval)
    return False


def _webconsole_start_notebook(port: int) -> None:
    """Start a Notebook-friendly WebConsole instance.

    also :
      - streams console terminal to file
      - shows 3 links table for local logging files
      - displays embedded iFrame on the homepage

    on Google Colab and Kaggle, uses an ngrok tunnel for external access.

    Parameters
    ----------
    port : int
        port to bind the web server on
    """
    from . import main as _main
    from .utils.execution.events import reset_for_restart as exec_reset_for_restart
    from .utils.executions.events import reset_for_restart as execs_reset_for_restart

    execs_reset_for_restart()
    exec_reset_for_restart()

    log_root = Config.get_web_server_logs_root()
    access_log_path = build_path(log_root, ("access.log",))
    error_log_path = build_path(log_root, ("error.log",))
    live_log_path = build_path(log_root, ("live_console.log",))

    import re

    # strip :
    #  - ANSI escapes
    #  - Rich markup tags
    #  - emoji
    # replace :
    #  - frame-drawing │ (U+2502) -> '|'
    #  - other frame-drawing (U+2500-257F) -> '-'
    _ANSI_RE = re.compile(
        r"\x1b\[[0-9;]*[mAKHF]|\[[^\[\]\']*\]" + r"|[\u2500-\u257f]|[\U00010000-\U0010FFFF]"
    )

    def _plain(m):
        if m.group() == "│":
            return "|"
        if "─" <= m.group() <= "╿":
            return "-"
        return ""

    class _PlainFormatter(logging.Formatter):
        def format(self, record):
            return _ANSI_RE.sub(_plain, record.getMessage())

    if live_log_path:
        _live_handler: _FlushingS3RotatingLogHandler | _FlushingRotatingFileHandler  # noqa: F821

        if is_s3_path(live_log_path):
            bucket, key = parse_s3_uri(live_log_path)

            class _FlushingS3RotatingLogHandler(S3RotatingLogHandler):
                def emit(self, record):
                    super().emit(record)
                    self.flush()

                def write_raw(self, data: str) -> None:
                    with self._lock:
                        self._buffer.write(data)
                        self._flush_locked()

            _live_handler = _FlushingS3RotatingLogHandler(
                bucket=bucket,
                key=key,
                backup_count=7,
            )
        else:
            os.makedirs(os.path.dirname(live_log_path), exist_ok=True)

            class _FlushingRotatingFileHandler(logging.handlers.TimedRotatingFileHandler):
                def emit(self, record):
                    super().emit(record)
                    self.flush()

                def write_raw(self, data: str) -> None:
                    if self.stream is not None:
                        self.stream.write(data)
                        self.flush()

            _live_handler = _FlushingRotatingFileHandler(
                live_log_path, when="midnight", backupCount=7, encoding="utf-8"
            )

        _live_handler.setLevel(logging.DEBUG)
        _live_handler.setFormatter(_PlainFormatter())
        logging.getLogger().addHandler(_live_handler)

    # start server (_logger_controller.activate() runs inside here)
    _main._webconsole_start(port=port)

    # wait for uvicorn dictConfig to finish (it wipes handlers)
    time.sleep(1.5)

    _SERVER_TERMINATED_MSG = (
        "   ######   ######   ######   "
        + "server thread terminated  "
        + "   ######   ######   ######\n"
    )
    _SERVER_FAILED_MSG = (
        "   ######   ######   ######   "
        + "server failed to start  "
        + "   ######   ######   ######\n"
    )

    # poll until first heartbeat so the iframe never shows a blank page
    if not _wait_for_server(f"http://localhost:{port}/"):
        logger.error(_SERVER_FAILED_MSG)
        return

    # resolve iframe URL; start ngrok tunnel when on Colab or Kaggle
    if _notebook_env() in ("colab", "kaggle"):
        display(HTML("⏳ spinning up ngrok tunnel, please wait..."))
        iframe_url = _ngrok_start(port)
        if iframe_url is None:
            # authentication failed
            # (feedback to user dealt with at this point already)
            _main.webconsole_shutdown()
            return
        display(HTML(f'<a href="{iframe_url}" target="_blank">{iframe_url}</a>'))
    else:
        iframe_url = f"http://localhost:{port}/"

    # poll proxy until up so the iframe never shows a blank page
    if not _wait_for_server(iframe_url):
        logger.error(_SERVER_FAILED_MSG)
        return

    clear_output(wait=True)

    # table + iframe after server is confirmed up
    logs = [
        ("access.log", access_log_path),
        ("error.log", error_log_path),
        ("live_console.log", live_log_path),
    ]
    rows = "".join(
        f"<tr><td>{name}</td>"
        + '<td style="white-space:nowrap">'
        + "tail -n 50 -f \"<a href='"
        + (p if is_s3_path(p) else f"file://{os.path.abspath(p)}")
        + f"' target='_blank'>{p}</a>\"</td></tr>"
        for name, p in logs
    )
    display(
        HTML(f"""
    <table>
      <thead><tr><th>Log</th><th>Path</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    <iframe src="{iframe_url}" width="100%" height="620"
            style="margin-top:10px;border:1px solid #ccc;display:block;"></iframe>
    """)
    )

    # --- deactivate rich logging, gate file handler to server thread only ---
    _main._logger_controller.deactivate()

    if live_log_path:

        class _ServerThreadFilter(logging.Filter):
            def filter(self, record):
                return threading.current_thread() is _main._server_thread

        _live_handler.addFilter(_ServerThreadFilter())

        # Thread-aware wrapper: only server thread writes go to file,
        # all other cells keep writing to real stdout/stderr
        _orig_stdout = sys.stdout
        _orig_stderr = sys.stderr

        class _ServerThreadStream:
            def __init__(self, original):
                self._original = original

            def write(self, data):
                if threading.current_thread() is _main._server_thread:
                    try:
                        _live_handler.write_raw(data)
                    except (ValueError, AttributeError):
                        pass
                else:
                    self._original.write(data)

            def flush(self):
                self._original.flush()
                try:
                    _live_handler.flush()
                except (ValueError, AttributeError):
                    pass

            def __getattr__(self, name):
                return getattr(self._original, name)

        sys.stdout = _ServerThreadStream(_orig_stdout)
        sys.stderr = _ServerThreadStream(_orig_stderr)

        def _write_termination_line():
            try:
                _live_handler.write_raw(_SERVER_TERMINATED_MSG)
            except (ValueError, AttributeError):
                pass

        def _cleanup_on_shutdown():
            if _main._server_thread:
                _main._server_thread.join()
            _write_termination_line()
            logging.getLogger().removeHandler(_live_handler)
            _live_handler.close()
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr

        import atexit

        atexit.register(_write_termination_line)

        threading.Thread(target=_cleanup_on_shutdown, daemon=True).start()


def _webconsole_shutdown_notebook():
    from . import main as _main

    if not _main._server or not hasattr(_main._server, "should_exit"):
        display(HTML("<b>\N{WARNING SIGN} Server is not running " + "in this process.</b>"))
        return

    display(HTML("<b>\N{OCTAGONAL SIGN} Shutting down server...</b>"))

    _main._server.force_exit = True
    _main._server.should_exit = True
    _main._server = None

    # signal SSE generators to exit cleanly
    # before killing the thread,
    # so their finally-blocks fire
    # and subscriber lists get cleared
    from .utils.execution.events import notify_server_shutdown as exec_notify_server_shutdown
    from .utils.executions.events import notify_server_shutdown as execs_notify_server_shutdown

    execs_notify_server_shutdown()
    exec_notify_server_shutdown()

    # give a chance to the thread to interrupt
    # but most likely wont due to client web-browser
    # holding open SSE conection(s)
    _main._server_thread.join(timeout=10)

    if _main._server_thread.is_alive():
        import ctypes

        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(_main._server_thread.ident), ctypes.py_object(SystemExit)
        )
        _main._server_thread.join(timeout=5)

    _main.release_server_lock()
    _main._process_has_server = False
    _main._running_port = None

    if _notebook_env() in ("colab", "kaggle"):
        _ngrok_stop()

    _main._logger_controller.deactivate()

    display(HTML("<b>\N{WHITE HEAVY CHECK MARK} Server is down.</b>"))
