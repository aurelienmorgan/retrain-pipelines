"""
Unit tests for retrain_pipelines.dag_engine.web_console.magic (%webconsole).

Real-code suite : no mock, no patch, anywhere. The magic function is
exercised end-to-end through IPython's own dispatch ; a real (plain,
non-ZMQ) InteractiveShell is instantiated per test through IPython's
public ``InteractiveShell.instance()`` API and the line magic is
registered into it through the public ``register_magic_function()``
API, so ``run_line_magic`` performs IPython's real argument-passing into
``webconsole(command, cell=None)``.

Import-time bootstrap : the magic module applies ``register_line_magic``
at import, which needs a live IPython shell (``get_ipython()`` is None
in a plain pytest process, hence collection would fail). This module
therefore instantiates a real shell through the public ``instance()``
API just for the duration of the ``magic`` import, then discards it
through ``clear_instance()`` so every test starts from a clean
singleton state. Per-test registration is done by the ``ipython_shell``
fixture, since ``register_line_magic`` returns the plain function and
``magics_manager.register()`` only accepts ``Magics`` classes/instances.

Inside the magic, ``get_ipython()`` resolves against the process-global
IPython singleton state : the RuntimeError branch is driven by the
genuinely uninitialized state (singleton snapshot/clear — arrangement,
not patching), the notebook dispatch by the real shell's real
``user_ns``. argparse and run_action run for real ; the actions they
dispatch are the same real implementations covered by
test_main_cli_utility.py, arranged through main module state only
(_process_has_server / _running_port / _server / _shutdown_event, all
restored by the web_console conftest). The fake server is a plain
object, not a mock. The plain InteractiveShell (as opposed to a
ZMQInteractiveShell) keeps ``in_notebook()`` False, so
``webconsole_start`` / ``webconsole_shutdown`` resolve to their
in-process implementations whose guards are the observable effects.

Log output is captured via the dag_engine subtree's capture_log fixture.
"""

import json
import logging
import threading

import pytest

import retrain_pipelines.dag_engine.web_console.main as main
from retrain_pipelines.dag_engine.config import WEBCONSOLE_CONFIG_ENTRIES

# magic.py applies @register_line_magic at import time, which needs a live
# IPython shell. Bring up a real one just for the import, then discard it so
# each test still starts from a clean singleton state.
from IPython.core.interactiveshell import InteractiveShell as _IS

_bootstrap_was_new = not _IS.initialized()
_IS.instance()
try:
    from retrain_pipelines.dag_engine.web_console import magic
finally:
    if _bootstrap_was_new:
        _IS.clear_instance()


class _FakeServer:
    """Minimal stand-in for a running uvicorn server.

    A plain object (not a mock) carrying exactly the attributes the real
    shutdown path reads and writes : should_exit / force_exit.
    """

    def __init__(self):
        self.should_exit = False
        self.force_exit = False


def _prime_running_kernel_server():
    """Arrange main as if a server were already running in this process.

    Returns the fake so assertions can inspect exit-flag mutation.
    """
    fake = _FakeServer()
    main._server = fake
    main._shutdown_event = threading.Event()
    main._shutdown_event.set()
    return fake


@pytest.fixture
def no_ipython_shell():
    """Force IPython's genuinely-uninitialized singleton state.

    Arrangement, not patching : the InteractiveShell singleton class
    attribute is snapshotted and cleared, so ``get_ipython()`` returns
    None exactly as in a plain Python process, and restored afterwards.
    """
    from IPython.core.interactiveshell import InteractiveShell

    saved_instance = InteractiveShell._instance
    InteractiveShell._instance = None
    yield
    InteractiveShell._instance = saved_instance


@pytest.fixture
def ipython_shell():
    """A real InteractiveShell with the %webconsole line magic registered.

    The shell comes from IPython's public ``instance()`` API. The magic is
    registered through the public ``register_magic_function()``, which accepts
    a plain function, so ``run_line_magic`` performs IPython's real
    dispatch. ``clear_instance()`` restores the singleton state afterwards.
    """
    from IPython.core.interactiveshell import InteractiveShell

    saved_instance = InteractiveShell._instance
    shell = InteractiveShell.instance()
    shell.register_magic_function(magic.webconsole, "line", "webconsole")
    yield shell
    InteractiveShell.clear_instance()
    if saved_instance is not None:
        InteractiveShell._instance = saved_instance


class TestWebconsoleMagic:
    def test_requires_notebook_environment(self, no_ipython_shell):
        """Without an active IPython shell, get_ipython() returns None and
        the magic refuses to run with a RuntimeError."""
        with pytest.raises(
            RuntimeError, match="must be run inside a Jupyter environment"
        ):
            magic.webconsole("status")

    def test_invalid_action_swallows_argparse_system_exit(self, ipython_shell, capsys):
        """argparse rejects an unknown action with SystemExit ; the magic
        catches it (usage was already written to stderr) and returns None
        instead of propagating."""
        result = ipython_shell.run_line_magic("webconsole", "NOT_AN_ACTION")
        assert result is None
        assert "invalid choice" in capsys.readouterr().err

    def test_status_reports_no_running_kernel_server(self, ipython_shell, capsys):
        """The status dispatch reports the absence of an in-process server."""
        ipython_shell.run_line_magic("webconsole", "status")
        out = capsys.readouterr().out.lower()
        assert "no webconsole running in this kernel" in out

    def test_status_reports_running_kernel_server(self, ipython_shell, capsys):
        """The status dispatch reports the in-process server with its port."""
        main._process_has_server = True
        main._running_port = 8000
        ipython_shell.run_line_magic("webconsole", "status")
        out = capsys.readouterr().out.lower()
        assert "running in this kernel" in out
        assert "8000" in out

    def test_start_refuses_second_instance_in_kernel(self, ipython_shell, capture_log):
        """start through the magic forwards to the real webconsole_start,
        whose per-process singleton guard fires against the arranged state
        and names both the running and the requested port."""
        main._process_has_server = True
        main._running_port = 9999
        with capture_log("", level=logging.WARNING) as captured:
            ipython_shell.run_line_magic("webconsole", "start -p 8000")
        assert "already running" in captured.getvalue()
        assert "on port 9999 in this process" in captured.getvalue()
        assert "on port 8000" in captured.getvalue()

    def test_shutdown_shuts_down_kernel_server(self, ipython_shell, capture_log):
        """shutdown through the magic runs the real webconsole_shutdown
        against the arranged running server : the exit-flag mutation, the
        clean-shutdown log and the server-reference clearing are the
        observable side effects."""
        fake_server = _prime_running_kernel_server()
        with capture_log("", level=logging.INFO) as captured:
            ipython_shell.run_line_magic("webconsole", "shutdown")
        assert fake_server.should_exit is True
        assert fake_server.force_exit is True
        assert main._server is None
        assert "server is down" in captured.getvalue().lower()

    def test_shutdown_warns_when_no_server_in_kernel(self, ipython_shell, capture_log):
        """With no server in the kernel, shutdown logs its warning and
        leaves main untouched."""
        with capture_log("", level=logging.WARNING) as captured:
            ipython_shell.run_line_magic("webconsole", "shutdown")
        assert "server is not running" in captured.getvalue().lower()

    def test_config_prints_effective_configuration(self, ipython_shell, capsys):
        """config through the magic prints every configuration entry and
        its description."""
        ipython_shell.run_line_magic("webconsole", "config")
        out = capsys.readouterr().out
        for env_name, _getter, description in WEBCONSOLE_CONFIG_ENTRIES:
            assert env_name in out
            assert description in out

    def test_config_json_filter_via_multi_token_command(self, ipython_shell, capsys):
        """The command string is split on whitespace, so multi-token
        commands (entry filter + --json) parse and dispatch correctly."""
        target_name = WEBCONSOLE_CONFIG_ENTRIES[0][0]
        ipython_shell.run_line_magic("webconsole", f"config {target_name} --json")
        report = json.loads(capsys.readouterr().out)
        assert [entry["name"] for entry in report] == [target_name]
