"""
execute() runs in a dedicated subprocess rather than in-process.

Some pipeline dependencies initialize C-level runtime state (GPU contexts,
distributed cluster sockets, native thread pools, …) that cannot be safely
inherited across fork boundaries or cleanly re-initialized within the same
process lifetime.  Running execute() in a subprocess guarantees a clean
slate for every pipeline run, regardless of what the calling process has
already imported or initialized.

params and result are exchanged through temp files (cloudpickle) because
that avoids any shared-memory or socket-based IPC that the C runtimes
above may interfere with.  retrain_pipeline_type is passed back separately
so it is available in os.environ before the result file is deserialized
(retrain-pipelines uses it to route module imports at load time).
"""

import argparse
import ast
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import traceback
from collections.abc import Callable
from typing import Any

import cloudpickle

from retrain_pipelines.__version__ import __version__
from retrain_pipelines.dag_engine.config import LAUNCHER_CONFIG_ENTRIES

_dag_render_cell_hash = None


def _print_root_cause(exc: BaseException) -> None:
    """Print the root cause of a (possibly wrapped) exception to stderr.

    The launcher subprocess pickles the exception raised by ``execute()``
    and re-raises it in the calling process. For ``TaskFuncException``
    and ``TaskMergeFuncException`` (see core.py), the original cause's
    type, message and formatted traceback are captured as strings at
    raise time so they survive the cross-process pickle round-trip.
    Print them here so the user sees the underlying error directly
    (e.g. in the notebook cell if in a notebook), not just the opaque
    wrapper message. Falls back to walking ``__cause__`` for exceptions
    without captured attrs.
    """
    cause_type = getattr(exc, "cause_type", None)
    cause_msg = getattr(exc, "cause_msg", None)
    cause_tb = getattr(exc, "cause_traceback", None)
    if cause_type is None and cause_msg is None and cause_tb is None:
        root = exc
        while root.__cause__ is not None:
            root = root.__cause__
        if root is not exc:
            cause_type = type(root).__name__
            cause_msg = str(root)
            cause_tb = "".join(traceback.format_exception(type(root), root, root.__traceback__))
    if cause_type is None and cause_msg is None:
        return
    print(
        f"\nRoot cause of `{type(exc).__name__}`:\n  {cause_type}: {cause_msg}\n",
        file=sys.stderr,
        flush=True,
    )
    if cause_tb:
        print(cause_tb, file=sys.stderr, flush=True)


def _run_helper(
    pipeline_fullpath: str,
    helper_body_tpl,
    pre_load: Callable | None = None,
    console_quiet: bool = False,
) -> Any:
    """
    Spawn a subprocess from helper_body_tpl(result_file).

    I.e. a callable that receives the result_file path
    and returns the helper script body.
    The helper script is placed under a subdir named after the pipeline's
    parent directory so that core.DAG.init derives the correct
    pipeline_name from __file__.
    Streams stdout/stderr, unpickles and returns the result payload.

    pre_load, if provided, is called after the subprocess completes
    and before the result file is deserialized.  Use it to prepare
    os.environ state that module __init__ code reads at import time
    (e.g. retrain_pipeline_type).
    """
    from retrain_pipelines.utils import in_notebook

    result_file = tempfile.mktemp(suffix=".pkl")
    _tmp_dir = tempfile.mkdtemp()
    # on Kaggle, mkdtemp() and the working dir both live under /tmp;
    # if mkdtemp() returns dirname(launch_dir), helper_dir == launch_dir,
    # causing a circular import; the nested mkdtemp works around that
    helper_dir = os.path.join(
        tempfile.mkdtemp(dir=_tmp_dir), os.path.basename(os.path.dirname(pipeline_fullpath))
    )
    os.makedirs(helper_dir)
    helper_file = os.path.join(helper_dir, os.path.basename(pipeline_fullpath))

    with open(helper_file, "w") as wf:
        wf.write(helper_body_tpl(result_file))

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "RP_CONSOLE_QUIET": "1" if console_quiet else "0"}
    proc = subprocess.Popen(
        [sys.executable, helper_file], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
    )

    if in_notebook():
        from rich.console import Console
        from rich.text import Text

        _nb_console = Console(
            file=sys.stdout,
            soft_wrap=False,
            width=1_000_000,
            force_terminal=True,
            legacy_windows=False,
        )

        def _relay(src, dst):
            for line in src:
                if not console_quiet:
                    _nb_console.print(
                        Text.from_ansi(line.decode("utf-8", errors="replace")), sep="", end=""
                    )

    else:

        def _relay(src, dst):
            for line in src:
                if not console_quiet:
                    dst.write(line.decode("utf-8", errors="replace"))
                    dst.flush()

    t_out = threading.Thread(target=_relay, args=(proc.stdout, sys.stdout))
    t_err = threading.Thread(target=_relay, args=(proc.stderr, sys.stderr))
    t_out.start()
    t_err.start()
    proc.wait()
    t_out.join()
    t_err.join()

    os.unlink(helper_file)
    shutil.rmtree(helper_dir, ignore_errors=True)
    shutil.rmtree(_tmp_dir, ignore_errors=True)

    if not os.path.exists(result_file):
        raise RuntimeError("Helper subprocess failed to produce a result.")

    if pre_load is not None:
        pre_load()

    with open(result_file, "rb") as rf:
        status, payload = cloudpickle.load(rf)
    os.unlink(result_file)

    if status == "err":
        _print_root_cause(payload)
        raise payload

    return payload


def _load_dag(dag_module_name: str) -> Any:
    """Import and validate the user's ``retrain_pipeline`` object.

    Resolves ``dag_module_name`` (already on ``sys.path``) and retrieves
    its ``retrain_pipeline`` attribute, verifying it is an instance of
    :class:`retrain_pipelines.dag_engine.core.core.DAG`.

    Raises
    ------
        ImportError: if the module exposes no ``retrain_pipeline``.
        TypeError: if ``retrain_pipeline`` is not a ``DAG`` instance.
    """
    import importlib

    from retrain_pipelines.dag_engine.core.core import DAG

    module = importlib.import_module(dag_module_name)
    try:
        dag = module.retrain_pipeline
    except AttributeError as exc:
        raise ImportError(
            f"module {dag_module_name!r} does not expose a 'retrain_pipeline' attribute"
        ) from exc
    if not isinstance(dag, DAG):
        raise TypeError(
            f"'retrain_pipeline' in module {dag_module_name!r} is {type(dag).__name__},"
            + " expected a DAG instance"
        )
    return dag


def launch(
    pipeline_fullpath: str,
    params: dict | None = None,
    console_quiet: bool = False,
):
    """Launch a pipeline execution."""
    params = params or {}

    from retrain_pipelines.dag_engine.rp_logging import RichLoggingController
    from retrain_pipelines.utils import animate_wave

    animate_wave(f"retrain-pipelines {__version__}", wave_length=6, delay=0.01, loops=2)

    dag_module_name = os.path.splitext(os.path.basename(pipeline_fullpath))[0]
    launch_dir = os.path.dirname(pipeline_fullpath)

    params_file = tempfile.mktemp(suffix=".pkl")
    env_file = tempfile.mktemp(suffix=".txt")

    with open(params_file, "wb") as wf:
        cloudpickle.dump(params, wf)

    def _helper_body(result_file):
        return f"""
import os, sys
os.environ['RP_LAUNCHER_SUBPROCESS'] = '1'
sys.path.insert(0, {repr(launch_dir)})
import cloudpickle
with open({repr(params_file)}, 'rb') as rf:
    params = cloudpickle.load(rf)
from retrain_pipelines.dag_engine.runtime import execute
from retrain_pipelines.launcher import _load_dag

try:
    retrain_pipeline = _load_dag({dag_module_name!r})
    result = ('ok', execute(retrain_pipeline, params=params))
except Exception as e:
    result = ('err', e)

with open({repr(env_file)}, 'w') as wf1:
    wf1.write(os.environ.get('retrain_pipeline_type', ''))

with open({repr(result_file)}, 'wb') as wf2:
    cloudpickle.dump(result, wf2)

os._exit(0)
"""

    def _pre_load():
        # ensure retrain-pipelines python modules
        # load properly for "context_dump"
        # and "final_result" (below) to unpickle successfully
        # if holding any reference to custom classes
        if os.path.exists(env_file):
            with open(env_file) as rf:
                retrain_pipeline_type = rf.read().strip()
            os.unlink(env_file)
            if retrain_pipeline_type:
                os.environ["retrain_pipeline_type"] = retrain_pipeline_type

    payload = _run_helper(
        pipeline_fullpath, _helper_body, pre_load=_pre_load, console_quiet=console_quiet
    )

    # print(f"os.environ['retrain_pipeline_type'] : {os.environ['retrain_pipeline_type']}")

    final_result, context_dump = payload
    if not console_quiet:
        logging_controller = RichLoggingController()
        logging_controller.activate()
        logging.getLogger().info(
            f"{context_dump['username']} - execution {context_dump['exec_id']} - "
            + f"{context_dump['pipeline_name']} - final result : {final_result}\n"
            + (
                f"model version blessed : {context_dump['model_version_blessed']}"
                if "model_version_blessed" in context_dump
                else ""
            )
        )
        logging_controller.deactivate()

    return payload


def dag_help(pipeline_fullpath: str):
    """
    Invoke retrain_pipeline.help() in a dedicated subprocess.

    logging.Logger.handle is patched
    before the pipeline module is imported
    to suppress retrain_pipelines log records
    emitted at DAG instantiation time,
    so only the help string itself is

    pipeline import failures are serialized and
    re-raised in the calling process.
    """
    dag_module_name = os.path.splitext(os.path.basename(pipeline_fullpath))[0]
    launch_dir = os.path.dirname(pipeline_fullpath)

    def _helper_body(result_file):
        return f"""
import os, sys, logging, cloudpickle

os.environ['RP_LAUNCHER_SUBPROCESS'] = '1'
sys.path.insert(0, {repr(launch_dir)})

_orig_handle = logging.Logger.handle
logging.Logger.handle = lambda self, record: (
    None if self.name.startswith('retrain_pipelines')
    else _orig_handle(self, record)
)

try:
    try:
        from retrain_pipelines.launcher import _load_dag
        retrain_pipeline = _load_dag({dag_module_name!r})
    except Exception as e:
        result = ('err', e)
    else:
        logging.Logger.handle = _orig_handle
        try:
            result = ('ok', retrain_pipeline.help())
        except Exception as e:
            result = ('err', e)
finally:
    logging.Logger.handle = _orig_handle

with open({repr(result_file)}, 'wb') as wf:
    cloudpickle.dump(result, wf)

os._exit(0)
"""

    return _run_helper(pipeline_fullpath, _helper_body)


def dag_render_svg(pipeline_fullpath: str) -> str | None:
    """
    Generate the HTML rendering in a dedicated subprocess.

    See ``dag_help`` for the Logger.handle patch rationale.
    """
    dag_module_name = os.path.splitext(os.path.basename(pipeline_fullpath))[0]
    launch_dir = os.path.dirname(pipeline_fullpath)

    def _helper_body(result_file):
        return f"""
import os, sys, logging
os.environ['RP_LAUNCHER_SUBPROCESS'] = '1'
sys.path.insert(0, {repr(launch_dir)})
import cloudpickle

_orig_handle = logging.Logger.handle
logging.Logger.handle = lambda self, record: \\
    None if self.name.startswith('retrain_pipelines') \\
    else _orig_handle(self, record)

try:
    try:
        from retrain_pipelines.launcher import _load_dag
        retrain_pipeline = _load_dag({dag_module_name!r})
    except Exception as e:
        result = ('err', e)
    else:
        logging.Logger.handle = _orig_handle
        try:
            from retrain_pipelines.dag_engine.renderer import dag_svg
            html_body_str = dag_svg(retrain_pipeline)
            result = ('ok', html_body_str)
        except Exception as e:
            result = ('err', e)
finally:
    logging.Logger.handle = _orig_handle

with open({repr(result_file)}, 'wb') as wf:
    cloudpickle.dump(result, wf)

os._exit(0)
"""

    return _run_helper(pipeline_fullpath, _helper_body)


def dag_render(pipeline_fullpath: str) -> None:
    """
    Render the pipeline's DAG as an interactive SVG in the notebook.

    Generates the HTML rendering in a dedicated subprocess
      - (see dag_help for the Logger.handle patch rationale).
    """
    html_body_str = dag_render_svg(pipeline_fullpath)

    if html_body_str is None:
        # case "not a fullpath to a valid pipeline module"
        return

    from IPython.display import HTML, display

    display(
        HTML(
            """
        <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lobster&amp;display=swap">
        <div style="
            background: rgba(128, 0, 128, 0.8);
            border: 4px solid #800080;
            border-radius: 8px;
            position: relative;
        ">
            """
            + html_body_str
            + """
            <div style="
                position: absolute;
                bottom: 10px;
                right: 10px;
                color: #800080;
                font-family: 'Lobster';
                font-weight: bold;
                font-size: 18px;
                text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
            ">
                retrain-pipelines
            </div>
        </div>
    """
        )
    )


################################################################
#               executor configuration entries                 #
################################################################
# The executor has no dedicated config file ; its configuration is
# entirely environment-driven (see dag_engine.config.Config).


def _config_report() -> list[dict]:
    """Resolve every executor configuration entry.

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
    for env_name, getter, description in LAUNCHER_CONFIG_ENTRIES:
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


def make_config_parser() -> argparse.ArgumentParser:
    """Build the ``retrain_pipelines config`` argument parser.

    Standalone parser : the 'config' action is not pipeline-bound
    (it takes no filefullname operand, unlike start/restart/help/render).
    It is fed only what follows the 'config' token, like the WebConsole's
    ``config`` sub-parser.
    """
    # bullet list generated from LAUNCHER_CONFIG_ENTRIES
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
        for env_name, _getter, entry_description in LAUNCHER_CONFIG_ENTRIES
    )
    parser = argparse.ArgumentParser(
        prog="retrain_pipelines config",
        description=(
            "Print the effective executor configuration.\n"
            "\n"
            "Each entry shows the RP_* environment variable name, its source "
            "('env' when set in the environment, 'default' otherwise) and the "
            "resolved value.\n"
            "\n"
            "Usage:\n"
            "  retrain_pipelines config\n"
            "  retrain_pipelines config RP_METADATASTORE_URL\n"
            "  retrain_pipelines config --json\n"
            "\n"
            "Configuration entries :\n"
            f"{config_bullets}\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.set_defaults(action="config")
    parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="optional RP_* environment variable name ; " + "prints that single entry only.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="output the configuration as JSON.",
    )
    return parser


def is_config_invocation(argv: list[str]) -> bool:
    """Tell whether *argv* is a standalone 'config' action invocation.

    The 'config' action is not pipeline-bound : it takes no filefullname
    operand. Only claim a leading 'config' token when it cannot be one,
    i.e. when it is not followed by one of the pipeline-bound actions
    (start, restart, help, render), so that a pipeline file literally
    named 'config' keeps its legacy ``retrain_pipelines config start``
    reading (filefullname='config').
    """
    return (
        bool(argv)
        and argv[0] == "config"
        and (len(argv) == 1 or argv[1] not in ("start", "restart", "help", "render"))
    )


################################################################


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="retrain_pipelines",
        description=(
            "Launch, inspect, or render a retrain-pipelines DAG.\n"
            "\n"
            "\n"
            "Usage:\n"
            "  retrain_pipelines pipeline.py start --exec-params <dict> --exec-workers <dict>\n"
            "  retrain_pipelines pipeline.py restart <restart_from> --exec-workers <dict>\n"
            "  retrain_pipelines pipeline.py help\n"
            "  retrain_pipelines pipeline.py render\n"
            "  retrain_pipelines config [NAME] [--json]\n"
            "\n"
            "Each action provides its own '--help' documentation.\n"
            "For example:\n"
            "  retrain_pipelines pipeline.py render --help\n"
            "\n"
            "The 'start' action returns the pipeline payload (final_result, context_dump).\n"
            "The 'restart' action re-executes from a task or task-group (not yet implemented).\n"
            "The 'help' action prints the pipeline's DAG help string.\n"
            "The 'render' action displays the DAG as an interactive SVG:\n"
            "  - in a notebook: inline via IPython.display.HTML\n"
            "  - in a CLI with TTY: opens the default web browser\n"
            "  - in a CLI without TTY: returns the innerHtml of the DOM element\n"
            "The 'config' action resolves and prints the effective executor configuration."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"retrain-pipelines {__version__}",
    )
    parser.add_argument(
        "filefullname",
        help="path to the python module holding the DAG declaration "
        + "(in a notebook, can also be a variable name holding the path).",
    )

    subparsers = parser.add_subparsers(
        dest="action",
        required=True,
        metavar="{start,restart,help,render,config}",
    )

    start_parser = subparsers.add_parser(
        "start",
        help="execute the pipeline and return the payload.",
        description=(
            "Execute the pipeline in a clean subprocess and return "
            "the payload (final_result, context_dump).\n"
            "\n"
            "Usage (notebook):\n"
            "  %retrain_pipelines pipeline.py start --exec-params <dict> --exec-workers <dict>\n"
            "\n"
            "Usage (CLI):\n"
            '  retrain_pipelines pipeline.py start --exec-params \'{"key": "val"}\' --exec-workers \'{"key": "val"}\''  # noqa: E501
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    start_parser.add_argument(
        "--exec-params",
        dest="exec_params",
        required=False,
        help="execution parameters as a dict literal "
        + '(e.g., --exec-params \'{"key": "val"}\'). '
        + "In a notebook, can also be a variable name holding a dict.",
    )
    start_parser.add_argument(
        "--exec-workers",
        dest="exec_workers",
        required=False,
        help="execution workers configuration (not yet implemented).",
    )
    start_parser.add_argument(
        "--console-quiet",
        action="store_true",
        default=False,
        help="suppress task traces from the cell/console "
        + "(default: traces go to cell/console, DB, and WebConsole).",
    )

    restart_parser = subparsers.add_parser(
        "restart",
        help="re-execute from a task or task-group (not yet implemented).",
        description=(
            "Re-execute the pipeline from a task or task-group.\n"
            "\n"
            "This action is not yet implemented."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    restart_parser.add_argument(
        "restart_from",
        help="task name (or task-group name) from which "
        + "last execution shall be re-initiated. "
        + "Required when action is 'restart'.",
    )

    subparsers.add_parser(
        "help",
        help="print the pipeline's DAG help string.",
        description=(
            "Print the pipeline's DAG help string.\n"
            "\n"
            "Usage (notebook):\n"
            "  %retrain_pipelines pipeline.py help\n"
            "\n"
            "Usage (CLI):\n"
            "  retrain_pipelines pipeline.py help"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers.add_parser(
        "render",
        help="display the DAG as an interactive SVG.",
        description=(
            "Display the DAG as an interactive SVG.\n"
            "\n"
            "Behavior by environment:\n"
            "  - in a notebook: inline via IPython.display.HTML\n"
            "  - in a CLI with TTY: opens the default web browser\n"
            "    on the rendered retraining pipeline\n"
            "  - in a CLI without TTY: returns the innerHtml\n"
            "    of the DOM element\n"
            "\n"
            "Usage (notebook):\n"
            "  %retrain_pipelines pipeline.py render\n"
            "\n"
            "Usage (CLI):\n"
            "  retrain_pipelines pipeline.py render"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    return parser


def validate_path(path: str) -> str | None:
    """Resolve to an absolute real path and verify the file exists.

    Returns the resolved path on success, prints to stderr and returns
    None on failure.
    """
    path = os.path.realpath(path)
    if not os.path.exists(path):
        print(f"Pipeline file not found: {path}", file=sys.stderr, flush=True)
        return None
    return path


def _fix_stripped_quotes(s: str) -> str:
    """Re-add double quotes around bare words stripped by the shell."""
    s = re.sub(r"([{,]\s*)([a-zA-Z_]\w*)\s*:", r'\1"\2":', s)

    def _quote_val(m):
        val = m.group(1)
        try:
            float(val)
            return m.group(0)
        except ValueError:
            return f': "{val}"'

    s = re.sub(r":\s*([a-zA-Z_.][\w./-]*)", _quote_val, s)

    def _quote_list_elem(m):
        prefix, val = m.group(1), m.group(2)
        try:
            float(val)
            return f"{prefix}{val}"
        except ValueError:
            return f'{prefix}"{val}"'

    s = re.sub(r"([,\[]\s*)([a-zA-Z_.][\w./-]*)", _quote_list_elem, s)
    return s


def resolve_dict(raw: str, ns: dict | None = None) -> dict:
    """Variable name or inline dict literal => dict."""
    _label = "%retrain_pipelines" if ns is not None else "retrain_pipelines"
    try:
        if ns is not None:
            value = eval(raw, ns)  # noqa: S307
        else:
            value = ast.literal_eval(raw)
    except Exception as e:
        if ns is None:
            try:
                value = ast.literal_eval(_fix_stripped_quotes(raw))
            except Exception:
                raise ValueError(f"{_label}: could not evaluate {raw!r}") from e
        else:
            raise ValueError(f"{_label}: could not evaluate {raw!r}") from e
    if not isinstance(value, dict):
        raise TypeError(f"{_label}: expected a dict, got {type(value).__name__}")
    return value


def run_action(args, ns: dict | None = None, filefullname: str | None = None) -> Any:
    """Dispatch parsed args to the matching launcher operation."""
    _label = "%retrain_pipelines" if ns is not None else "retrain_pipelines"

    if args.action == "restart":
        if getattr(args, "restart_from", None) is None:
            print(
                f"{_label}: 'restart' must be followed"
                + " by a task name (or task-group name) argument.",
                file=sys.stderr,
                flush=True,
            )
            return

        raise NotImplementedError(
            f"the {args.action} action is not supported yet in retrain-pipelines v{__version__}"
        )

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

    if filefullname is None and ns is None:
        filefullname = validate_path(args.filefullname)
    if filefullname is None:
        return

    if args.action == "help":
        result = dag_help(filefullname)
        if result:
            print(result)
        return

    if args.action == "render":
        if ns is not None:
            dag_render(filefullname)
        else:
            html_body_str = dag_render_svg(filefullname)
            html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lobster&amp;display=swap">
</head>
<body style="margin: 0; padding: 20px;">
    <div style="
        background: rgba(128, 0, 128, 0.8);
        border: 4px solid #800080;
        border-radius: 8px;
        position: relative;
    ">
        {html_body_str}
        <div style="
            position: absolute;
            bottom: 10px;
            right: 10px;
            color: #800080;
            font-family: 'Lobster';
            font-weight: bold;
            font-size: 18px;
            text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
        ">
            retrain-pipelines
        </div>
    </div>
</body>
</html>"""
            if sys.stdout.isatty():
                from retrain_pipelines.utils.utils import webbrowser_open

                tmp_file = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w")
                tmp_file.write(html_doc)
                tmp_file.close()

                webbrowser_open([tmp_file.name])
            else:
                return html_doc
        return

    # restart_from = args.restart_from  # TODO
    exec_params = (
        resolve_dict(args.exec_params, ns)
        if getattr(args, "exec_params", None) is not None
        else None
    )
    # exec_workers = (                  # TODO
    # resolve_dict(args.exec_workers, ns) if args.exec_workers is not None else None
    # )

    return launch(
        filefullname, params=exec_params, console_quiet=getattr(args, "console_quiet", False)
    )


def cli_utility() -> None:
    os.environ["RP_CLI_UTILITY_LAUNCHED"] = "True"
    argv = sys.argv[1:]
    if is_config_invocation(argv):
        # 'config' is not pipeline-bound : unlike start/restart/help/render,
        # it takes no filefullname operand. Dispatch it to its own parser
        # ahead of make_parser(), whose required filefullname positional
        # would otherwise swallow the 'config' token.
        # make_config_parser() itself is fed only what follows that token.
        return run_action(make_config_parser().parse_args(argv[1:]), ns=None)

    # past this point, every action is pipeline-bound and requires a filename
    if (
        argv
        and argv[0] in ("start", "restart", "help", "render")
        and (len(argv) == 1 or argv[1] not in ("start", "restart", "help", "render"))
    ):
        make_parser().error(
            f"'{argv[0]}' must be preceded by the pipeline file : "
            f"retrain_pipelines pipeline.py {argv[0]} ..."
        )

    for flag in ("--exec-params", "--exec-workers"):
        if flag in argv:
            idx = argv.index(flag)
            parts = []
            i = idx + 1
            while i < len(argv) and not argv[i].startswith("--"):
                parts.append(argv[i])
                i += 1
            if len(parts) > 1:
                joined = " ".join(parts)
                argv = argv[: idx + 1] + [joined] + argv[i:]
    args = make_parser().parse_args(argv)
    return run_action(args, ns=None)


if __name__ == "__main__":
    launch(os.path.realpath(__file__))
