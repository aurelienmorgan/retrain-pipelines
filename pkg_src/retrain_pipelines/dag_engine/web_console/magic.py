"""
Importable Jupyter line magic: %webconsole.

Usage in a notebook:
    %load_ext retrain_pipelines.load_magics

    %webconsole start --port 5002
    %webconsole shutdown
    %webconsole status
    %webconsole config
"""

from IPython import get_ipython
from IPython.core.magic import register_line_magic

from .main_cli_utility import make_parser, run_action


@register_line_magic
def webconsole(command: str, cell: str | None = None) -> None:
    """Line magic implementation."""
    # ####################################################
    # retrieve parameters values from notebook namespace #
    # ##
    ip = get_ipython()
    if ip is None:
        raise RuntimeError("%webconsole must be run inside a Jupyter environment.")

    parser = make_parser()
    try:
        args = parser.parse_args(command.split())
    except SystemExit:
        # error message already written to stderr at this point
        return
    ######################################################

    run_action(args, ns=ip.user_ns)
