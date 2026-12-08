"""
Importable Jupyter line magic: %retrain_pipelines.

Usage in a notebook:
    %load_ext retrain_magic

    %retrain_pipelines filefullname start --exec-params params
    %retrain_pipelines /path/to/file start --exec-params params
    %retrain_pipelines filefullname restart checkpoint_name --exec-params params
    %retrain_pipelines /path/to/file restart checkpoint_name --exec-params params
"""

from IPython import get_ipython
from IPython.core.magic import register_line_magic

from .launcher import make_parser, run_action, validate_path


def _tokenize(command: str) -> list:
    """Split a magic command line into tokens.

    Keeping brace-delimited dict literals intact
    as single tokens.
    """
    tokens = []
    i = 0
    n = len(command)
    while i < n:
        if command[i].isspace():
            i += 1
        elif command[i] == "{":
            depth, j = 0, i
            while j < n:
                if command[j] == "{":
                    depth += 1
                elif command[j] == "}":
                    depth -= 1
                j += 1
                if depth == 0:
                    break
            tokens.append(command[i:j])
            i = j
        else:
            j = i
            while j < n and not command[j].isspace():
                j += 1
            tokens.append(command[i:j])
            i = j
    return tokens


def resolve_path_str(raw: str, ns: dict) -> str:
    """Turn "Variable name" (if exists) into its string value.

    Otherwise treat as raw path string (quoted or unquoted).
    """
    if raw in ns:
        value = ns[raw]
        if not isinstance(value, str):
            raise TypeError(
                f"%retrain_pipelines: {raw!r} must resolve to a str, got {type(value).__name__}"
            )
        return value
    if len(raw) >= 2 and ((raw[0] == '"' and raw[-1] == '"') or (raw[0] == "'" and raw[-1] == "'")):
        return raw[1:-1]
    return raw


@register_line_magic
def retrain_pipelines(command: str) -> None:
    """Line magic implementation."""
    # ###################################################
    # retrieve parameters values from notebook namespace #
    # ##
    ip = get_ipython()
    if ip is None:
        raise RuntimeError("%retrain_pipelines must be run " + "inside a Jupyter environment.")

    parser = make_parser()
    try:
        args = parser.parse_args(_tokenize(command))
    except SystemExit:
        # error message already written to stderr at this point
        return
    ######################################################

    ns = ip.user_ns
    if args.action == "restart":
        return run_action(args, ns=ns, filefullname=None)
    filefullname = validate_path(resolve_path_str(args.filefullname, ns))
    return run_action(args, ns=ns, filefullname=filefullname)


def load_ipython_extension(ipython):
    """Load the magic in a notebook.

    Any module file that define a function
    named `load_ipython_extension`
    can be loaded via `%load_ext module.path`
    or be configured to be autoloaded
    by IPython at startup time.
    """
    ipython.register_magic_function(retrain_pipelines, magic_kind="line")
