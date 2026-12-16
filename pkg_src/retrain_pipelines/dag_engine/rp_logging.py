import builtins
import inspect
import io
import logging
import os
import re
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from types import FrameType
from typing import Any

from rich.console import Console
from rich.highlighter import ReprHighlighter
from rich.text import Text

from ..utils import in_notebook
from ..utils.s3_utils import S3TextStream, is_s3_path

if in_notebook():
    from .nb_console_print import nb_activate, nb_console_print, nb_deactivate


def console_silenced() -> bool:
    """Whether console/cell output is silenced in this launcher subprocess.

    Returns True only when both:
      - ``RP_LAUNCHER_SUBPROCESS`` is set (we are inside a launcher-spawned
        subprocess, not the caller process).
      - ``RP_CONSOLE_QUIET`` is ``"1"`` (the ``--console-quiet`` flag was
        passed by the user).

    When True, all console/cell printing is suppressed while DB writes
    and WebConsole SSE streaming continue to operate normally.
    """
    return (
        os.environ.get("RP_LAUNCHER_SUBPROCESS") == "1"
        and os.environ.get("RP_CONSOLE_QUIET") == "1"
    )


# Module-level controller instance for picklable print wrapper
_global_controller = None


def _patched_print(*args: Any, **kwargs: Any) -> Any:
    """Module-level print wrapper for cloudpickle compatibility."""
    if _global_controller is not None and _global_controller._active:
        return _global_controller._custom_print(*args, **kwargs)
    else:
        # Fallback to original print
        orig = _global_controller._orig_print if _global_controller else builtins.__dict__["print"]
        return orig(*args, **kwargs)


def _patched_stdout_write(s: str) -> Any:
    """Module-level stdout.write wrapper for cloudpickle compatibility."""
    if _global_controller is not None and _global_controller._active:
        return _global_controller._custom_write(s, False)
    else:
        orig = (
            _global_controller._orig_stdout_write
            if _global_controller
            else sys.__stdout__.write
            if sys.__stdout__
            else sys.stdout.write
        )
        return orig(s)


def _patched_stderr_write(s: str) -> Any:
    """Module-level stderr.write wrapper for cloudpickle compatibility."""
    if _global_controller is not None and _global_controller._active:
        return _global_controller._custom_write(s, True)
    else:
        orig = (
            _global_controller._orig_stderr_write
            if _global_controller
            else sys.__stderr__.write
            if sys.__stderr__
            else sys.stderr.write
        )
        return orig(s)


class CustomRichHandler(logging.Handler):
    """
    Rich handler that ALWAYS writes to CURRENT sys.stdout/sys.stderr.

    This guarantees compatibility with StreamToDb redirection.
    """

    LEVEL_STYLES = {
        "DEBUG": "bright_cyan",
        "INFO": "",
        "WARNING": "yellow",
        "ERROR": "bold red",
        "CRITICAL": "bold white on red",
    }

    def __init__(self, markup: bool = True, level=logging.NOTSET):
        super().__init__(level=level)
        self.markup = markup
        self.highlighter = ReprHighlighter()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            # IMPORTANT:
            # Console must bind to sys.stdout/sys.stderr AT EMIT TIME
            console = Console(
                file=sys.stderr if record.levelno >= logging.WARNING else sys.stdout,
                soft_wrap=False,
                width=1_000_000,
                force_terminal=True,
                legacy_windows=False,
            )

            ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:-3]
            timestamp = Text(f"[{ts}] ", style="bright_black")

            level_text = Text()
            if record.levelname != "INFO":
                style = self.LEVEL_STYLES.get(record.levelname, "")
                level_text = Text(f"{record.levelname}: ", style=style)

            filename = os.path.basename(record.pathname)
            if "traceback.py" == filename:
                parsed_traceback = parse_msg(record.getMessage())
                if parsed_traceback is not None:
                    (full_path, lineno, msg_str) = parsed_traceback
                    filename = os.path.basename(full_path)
                else:
                    full_path = record.pathname
                    lineno, msg_str = record.lineno, record.getMessage()
            else:
                full_path = record.pathname
                lineno, msg_str = record.lineno, record.getMessage()

            path = Text.assemble((f"{filename}:{lineno}", f"link file://{full_path}"))
            path.append(
                Text(" ")
                + Text(
                    f" {record.name} {os.getpid()} ",
                    style="italic rgb(78,78,78) on rgb(26,26,26)",
                )
                + Text(" ")
            )
            path.append("\n")

            body = Text.from_markup(msg_str) if self.markup else Text(msg_str)
            body = self.highlighter(body)

            rich_formatted_message = Text.assemble(
                # Text(str(console.file.__class__.__name__)),
                timestamp,
                level_text,
                path,
                body,
            )

            ########################################
            # console.print(rich_formatted_message, sep="")
            ########################################
            from rich.console import Capture

            with Capture(console) as capture:
                console.print(rich_formatted_message, sep="")

            ansi_output = capture.get()
            # print(repr(ansi_output))  # '\x1b[1ma message in bold\x1b[0m'
            from retrain_pipelines.dag_engine.core.core import StreamToDb

            if not in_notebook() or isinstance(console.file, StreamToDb):
                console.file.write(ansi_output)  # explicit call
                # to StreamToDb.write
                # for task-traces contexts
                # when execution runs
                # in a Notebook cell
            if in_notebook() and not console_silenced():
                nb_console_print(console, rich_formatted_message)
            console.file.flush()

        except Exception:
            self.handleError(record)


def parse_msg(message_string: str) -> tuple[str, int, str] | None:
    m = re.search(r'File "([^"]+)", line (\d+), in .*?\n(.*)', message_string, re.S)
    return (m.group(1).strip(), int(m.group(2)), m.group(3).strip()) if m else None


class RichLoggingController:
    """Controller that activates/deactivates Rich logging and I/O patches."""

    def _reset_state(self) -> None:
        self._active = False

        self._orig_getLogger = logging.getLogger
        self._orig_print = builtins.print

        ########################################
        # CRITICAL : Prevent state tangle. If sys.stdout.write is already
        # patched by us, do not capture the patch as the original.
        _stdout_write = sys.stdout.write
        if _stdout_write is _patched_stdout_write:
            self._orig_stdout_write = (
                _global_controller._orig_stdout_write
                if _global_controller
                else (sys.__stdout__ or sys.stdout).write
            )
        else:
            self._orig_stdout_write = _stdout_write

        _stderr_write = sys.stderr.write
        if _stderr_write is _patched_stderr_write:
            self._orig_stderr_write = (
                _global_controller._orig_stderr_write
                if _global_controller
                else (sys.__stderr__ or sys.stderr).write
            )
        else:
            self._orig_stderr_write = _stderr_write
        ########################################

        self._orig_root_level = logging.getLogger().level

        warnings_logger = logging.getLogger("py.warnings")
        self._warnings_handler_backup = list(warnings_logger.handlers)
        self._warnings_level_backup = warnings_logger.level
        self._warnings_propagate_backup = warnings_logger.propagate

        self._logger_to_rich: dict[str | None, logging.Logger] = {}
        self._logger_handler_backup: dict[str | None, list[logging.Handler]] = {}

    def __init__(self) -> None:
        self._reset_state()

    def __getstate__(self) -> dict[str, bool]:
        """Prepare controller for pickling - mark as inactive."""
        builtins.print = self._orig_print
        return {"_active": False}

    def __setstate__(self, state: dict[str, bool]) -> None:
        """Restore controller after unpickling - reinitialize in subprocess."""
        self._reset_state()
        builtins.print = _patched_print
        self._active = False

    def _getLogger_wrapped(self, name: str | None = None) -> logging.Logger:
        """Monkey-patch replacement for ``logging.getLogger``.

        Installed by ``activate()`` to intercept *every* logger access
        made while the controller is active, so that:

          - StreamHandlers pointing at ``sys.stdout``/``sys.stderr``
            are swapped for :class:`CustomRichHandler` (which always
            binds to the *current* streams at emit time, surviving the
            stdout/stderr redirections performed by task workers and
            by the notebook WebConsole live-log capture).
          - The root and package loggers get a ``CustomRichHandler``
            and their level is dropped to DEBUG so cell-level logs
            surface without per-logger boilerplate.
          - The *pre-activation* handler list of every logger that will
            be touched is snapshotted into ``_logger_handler_backup``
            so ``deactivate()`` can restore it exactly — including
            StreamHandlers that get converted into CustomRichHandler
            and would otherwise be lost.

        Uvicorn-owned loggers (``uvicorn``, ``uvicorn.error``,
        ``uvicorn.access``) are intentionally excluded from both
        modification *and* snapshotting: they are owned by uvicorn's
        own ``dictConfig`` (run during ``Server.serve()``) and may
        additionally receive the ``WebSocketLogHandler`` lazily
        registered on first WS client connect. Snapshotting them
        would let ``deactivate()`` overwrite those runtime-configured
        handlers with a stale pre-activation snapshot — silently
        killing access-log streaming whenever the controller is
        deactivated mid-server-life (notebook WebConsole start,
        and every ``runtime.execute()`` activation cycle).

        Parameters
        ----------
        name : str | None
            Logger name; ``None`` resolves to the root logger, as
            in the standard library.

        Returns
        -------
        logging.Logger
            The requested logger, possibly with its handlers
            rewritten as described above.
        """
        logger = self._orig_getLogger(name)

        if name in self._logger_to_rich:
            return logger

        # uvicorn loggers are owned by uvicorn's dictConfig ;
        # skip them entirely so deactivate() never restores a
        # stale handler snapshot over the dictConfig-configured
        # handlers (which would wipe file_access_handler and any
        # WebSocketLogHandler added on first WS client connect).
        if name and name.startswith("uvicorn"):
            self._logger_to_rich[name] = logger
            return logger

        # Snapshot original handlers BEFORE any modification
        # so deactivate() can restore them (including pre-existing
        # StreamHandlers that get converted into CustomRichHandler).
        self._logger_handler_backup[name] = list(logger.handlers)

        package_name = __name__.split(".")[0]

        # 1) Convert existing into ``CustomRichHandler``
        if not (name and name.startswith("uvicorn")) and isinstance(logger, logging.Logger):
            logger.handlers = [
                CustomRichHandler(markup=True, level=h.level)
                if (
                    isinstance(h, logging.StreamHandler)
                    and getattr(h, "stream", None) in {sys.stdout, sys.stderr}
                )
                else h
                for h in logger.handlers
            ]

        # 2) add ``CustomRichHandler`` if none already present
        if (not name or package_name == name) and not any(
            isinstance(h, CustomRichHandler) for h in logger.handlers
        ):
            logger.handlers += [CustomRichHandler(markup=True)]

        self._logger_to_rich[name] = logger

        return logger

    def activate(self) -> None:
        """Install patches (idempotent)."""
        global _global_controller

        if self._active:
            return

        _global_controller = self

        if in_notebook():
            nb_activate(self._orig_stdout_write)

        logging.getLogger = self._getLogger_wrapped

        package_name = __name__.split(".")[0]
        logging.getLogger(package_name).setLevel(logging.DEBUG)
        logging.getLogger(package_name).propagate = False
        logging.getLogger().setLevel(logging.INFO)

        for name, logger in logging.root.manager.loggerDict.items():
            if name == "rich":
                continue
            if isinstance(logger, logging.Logger):
                logging.getLogger(logger.name)

        warnings_logger = logging.getLogger("py.warnings")
        warnings_logger.handlers = []
        warnings_logger.addHandler(CustomRichHandler(markup=True))
        warnings_logger.propagate = False
        warnings_logger.setLevel(logging.WARNING)

        builtins.print = _patched_print
        sys.stdout.write = _patched_stdout_write  # type: ignore[method-assign]
        sys.stderr.write = _patched_stderr_write  # type: ignore[method-assign]

        self._active = True

    def deactivate(self) -> None:
        """Remove patches and restore originals (idempotent)."""
        global _global_controller

        if not self._active:
            return

        if in_notebook():
            nb_deactivate()

        logging.getLogger = self._orig_getLogger
        logging.getLogger().setLevel(self._orig_root_level)

        builtins.print = self._orig_print
        sys.stdout.write = self._orig_stdout_write  # type: ignore[method-assign]
        sys.stderr.write = self._orig_stderr_write  # type: ignore[method-assign]

        warnings_logger = logging.getLogger("py.warnings")
        warnings_logger.handlers = self._warnings_handler_backup
        warnings_logger.level = self._warnings_level_backup
        warnings_logger.propagate = self._warnings_propagate_backup

        # restore original handlers (including pre-existing StreamHandlers
        # that were converted into CustomRichHandler during activation)
        for logger_name, backup_handlers in self._logger_handler_backup.items():
            logger = logging.getLogger(logger_name)
            logger.handlers = list(backup_handlers)

        self._logger_to_rich.clear()
        self._logger_handler_backup.clear()

        _global_controller = None
        self._active = False

    def _rich_emit(
        self,
        source_name: str,
        args_or_text: Any = None,
        is_err: bool = False,
        frame_offset: int = 2,
        **kwargs: Any,
    ) -> None:
        """Unify Rich emit for print/write.

        ALWAYS writes to CURRENT sys.stdout/sys.stderr.
        """
        import inspect
        import os
        import sys
        from datetime import datetime

        from rich.console import Console
        from rich.highlighter import ReprHighlighter
        from rich.text import Text

        stream = sys.stderr if is_err else sys.stdout

        console = Console(
            file=stream,
            soft_wrap=False,
            width=1_000_000,
            force_terminal=True,
            legacy_windows=False,
        )

        highlighter = ReprHighlighter()

        frame: FrameType | None = inspect.currentframe()
        if frame is None:
            return
        for _ in range(frame_offset):
            if frame.f_back is None:
                break
            frame = frame.f_back

        filename = os.path.basename(frame.f_code.co_filename)

        if "traceback.py" == filename:
            if isinstance(args_or_text, str):
                msg_str = args_or_text.rstrip("\n")
            else:
                msg_str = " ".join(str(a) for a in args_or_text)
            parsed_traceback = parse_msg(msg_str)

            if parsed_traceback is not None:
                (full_path, lineno, msg_str) = parsed_traceback
                filename = os.path.basename(full_path)
            else:
                full_path = frame.f_code.co_filename
                lineno = frame.f_lineno
        else:
            full_path = frame.f_code.co_filename
            lineno = frame.f_lineno
            if isinstance(args_or_text, str):
                msg_str = args_or_text.rstrip("\n")
            else:
                msg_str = " ".join(str(a) for a in args_or_text)

        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        timestamp = Text(f"[{ts}] ", style="bright_black")

        path = Text.assemble((f"{filename}:{lineno}", f"link file://{full_path}"))
        path.append(
            Text(" ")
            + Text(
                f" {source_name} {os.getpid()} ",
                style="italic rgb(78,78,78) on rgb(26,26,26)",
            )
            + Text(" ")
        )
        path.append("\n")

        ########################################
        body = Text.from_markup(msg_str)
        ########################################
        #      DEBUG STACK       -  BEGIN      #
        ########################################
        """
        stack = inspect.stack()
        frames_info = []
        for frame_info in stack: # [frame_offset:]:
            fname = os.path.basename(frame_info.filename)
            lineno = frame_info.lineno
            frames_info.append(f"{fname}:{lineno}")

            all_frames_str = "\n".join(frames_info)
        body = Text.from_markup(msg_str + "\n" + all_frames_str)
        """
        ########################################
        #      DEBUG STACK       -   END       #
        ########################################
        body = highlighter(body)

        rich_formatted_message = Text.assemble(
            # Text(str(console.file.__class__.__name__)),
            timestamp,
            path,
            body,
        )

        ########################################
        # end = kwargs.get("end", "\n")
        # console.print(rich_formatted_message, end=end)
        ########################################
        from rich.console import Capture

        with Capture(console) as capture:
            console.print(rich_formatted_message, sep="")

        ansi_output = capture.get()
        # print(repr(ansi_output))  # '\x1b[1ma message in bold\x1b[0m'
        from retrain_pipelines.dag_engine.core.core import StreamToDb

        if not in_notebook() or isinstance(console.file, StreamToDb):
            console.file.write(ansi_output)  # explicit call
            # to StreamToDb.write
            # for task-traces contexts
            # when execution runs
            # in a Notebook cell
        if in_notebook() and not console_silenced():
            nb_console_print(console, rich_formatted_message)
        console.file.flush()

    def _custom_print(self, *args: Any, **kwargs: Any) -> None:
        from retrain_pipelines.dag_engine.core.core import StreamToDb

        if (
            "file" in kwargs
            and kwargs["file"] is not None
            and not isinstance(kwargs["file"], StreamToDb)
        ):
            return self._orig_print(*args, **kwargs)

        is_err = (
            "file" in kwargs and isinstance(kwargs["file"], StreamToDb) and kwargs["file"].is_err
        )

        self._rich_emit("print", args, is_err, **kwargs, frame_offset=3)  # (2 if is_err else 3))

    def _custom_write(self, s: str, is_err: bool = False) -> int | None:
        original = self._orig_stderr_write if is_err else self._orig_stdout_write

        if not str(s).strip():
            return original(s)

        frame: FrameType | None = inspect.currentframe()

        if frame:
            try:
                frame = frame.f_back
                while frame is not None:
                    module = frame.f_globals.get("__name__", "")
                    func_name = frame.f_code.co_name

                    if (
                        module.startswith("code")
                        or module.startswith("codeop")
                        or func_name == "excepthook"
                    ):
                        return original(s)

                    if (
                        module.startswith("rich.console")
                        or module.startswith("rich.live")
                        or func_name in ("_rich_emit", "emit")
                    ):
                        return None if in_notebook() else original(s)

                    frame = frame.f_back
            except Exception:
                return original(s)
            finally:
                del frame

        try:
            self._rich_emit(
                "write", s, is_err, frame_offset=(4 + (2 if in_notebook() else 0))
            )  # frame_offset 4
            # in notebook: 6, due to "write" specific routing
            return len(s)
        except Exception:
            return original(s)


@contextmanager
def rp_redirect_stdout(target: str):
    """Generate context manager to redirect streamhandlers.

    when RichLoggingController is active.

    Temporarily deactivates the controller
    and adds a basic StreamHandler AFTER
    redirecting, so it writes to the redirected stream.

    Parameters
    ----------
    target : str
        File path (local or S3 URI) to redirect stdout to.

    Examples
    --------
    >>> with rp_redirect_stdout('output.txt'):
    ...     print("This goes to the file")
    ...     logging.warning("This too, plain format")
    """
    file_ctx: io.TextIOBase
    if is_s3_path(target):
        file_ctx = S3TextStream(target)
    else:
        # Ensure local directory exists
        local_dir = os.path.dirname(target)
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)
        file_ctx = open(target, "w", encoding="utf-8")

    with file_ctx as file_obj:
        if _global_controller is None or not _global_controller._active:
            # Controller not active, use normal redirect
            with redirect_stdout(file_obj), redirect_stderr(file_obj):
                yield
        else:
            controller = _global_controller
            controller.deactivate()

            # CRITICAL : Clear handlers on ALL loggers to prevent old
            # StreamHandlers (which hold references to the OLD sys.stdout)
            # from causing recursion or leaking logs. We restore them on exit.
            logger_manager = logging.Logger.manager
            all_loggers = [logging.getLogger()] + [
                logger
                for logger in logger_manager.loggerDict.values()
                if isinstance(logger, logging.Logger)
            ]

            original_handlers = {}
            for logger in all_loggers:
                original_handlers[logger.name] = list(logger.handlers)
                logger.handlers = []

            try:
                with redirect_stdout(file_obj), redirect_stderr(file_obj):
                    # Create handler AFTER redirect
                    # so sys.stdout is already the file
                    root_logger = logging.getLogger()

                    # make sys.stdout BE the file
                    temp_handler = logging.StreamHandler(file_obj)
                    temp_handler.setFormatter(
                        logging.Formatter("%(levelname)s:%(name)s:%(message)s")
                    )
                    root_logger.addHandler(temp_handler)

                    try:
                        yield
                    finally:
                        # Clean up temp handler
                        root_logger.removeHandler(temp_handler)
            finally:
                # Restore the original handlers on all loggers
                for logger_name, handlers in original_handlers.items():
                    logging.getLogger(logger_name).handlers = handlers
                # Reactivate controller
                controller.activate()
