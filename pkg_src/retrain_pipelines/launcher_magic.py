"""
Importable Jupyter line magic: %retrain_pipelines.

Usage in a notebook:
    %load_ext retrain_pipelines.load_magics

    %retrain_pipelines filefullname start --exec-params params --exec-workers workers
    %retrain_pipelines /path/to/file start --exec-params params --exec-workers workers
    %retrain_pipelines filefullname restart checkpoint_name --exec-workers workers
    %retrain_pipelines /path/to/file restart checkpoint_name --exec-workers workers
    %retrain_pipelines config [NAME] [--json]
"""

from IPython import get_ipython
from IPython.core.magic import register_line_magic

from .launcher import (
    is_config_invocation,
    make_config_parser,
    make_parser,
    run_action,
    validate_path,
)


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
    # ####################################################
    # retrieve parameters values from notebook namespace #
    # ##
    ip = get_ipython()
    if ip is None:
        raise RuntimeError("%retrain_pipelines must be run inside a Jupyter environment.")

    tokens = _tokenize(command)
    if is_config_invocation(tokens):
        # 'config' is not pipeline-bound : unlike start/restart/help/render,
        # it takes no filefullname operand. Dispatch it to its own parser
        # ahead of make_parser(), whose required filefullname positional
        # would otherwise swallow the 'config' token.
        # make_config_parser() itself is fed only what follows that token.
        try:
            args = make_config_parser().parse_args(tokens[1:])
        except SystemExit:
            # error message already written to stderr at this point
            return
        return run_action(args, ns=ip.user_ns)

    # past this point, every action is pipeline-bound and requires a filename
    parser = make_parser()
    try:
        if (
            tokens
            and tokens[0] in ("start", "restart", "help", "render")
            and (len(tokens) == 1 or tokens[1] not in ("start", "restart", "help", "render"))
        ):
            parser.error(
                f"'{tokens[0]}' must be preceded by the pipeline file : "
                f"%retrain_pipelines pipeline.py {tokens[0]} ..."
            )
        args = parser.parse_args(tokens)
    except SystemExit:
        # error message already written to stderr at this point
        return
    ######################################################

    ns = ip.user_ns
    if args.action == "restart":
        return run_action(args, ns=ns, filefullname=None)
    filefullname = validate_path(resolve_path_str(args.filefullname, ns))
    return run_action(args, ns=ns, filefullname=filefullname)
