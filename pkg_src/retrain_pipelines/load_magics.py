"""
Loading this extension registers both line magics.

the %retrain_pipelines and the %webconsole line magic,
in one shot.
"""

from .dag_engine.web_console.magic import webconsole
from .launcher_magic import retrain_pipelines


def load_ipython_extension(ipython):
    """Load the magic in a notebook.

    Any module file that define a function
    named `load_ipython_extension`
    can be loaded via `%load_ext module.path`
    or be configured to be autoloaded
    by IPython at startup time.
    """
    ipython.register_magic_function(retrain_pipelines, magic_kind="line")
    ipython.register_magic_function(webconsole, magic_kind="line")
