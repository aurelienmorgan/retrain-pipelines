import importlib.util
import itertools
import json
import logging
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import webbrowser
from collections.abc import Callable
from datetime import datetime, timezone
from functools import lru_cache
from os import _Environ
from textwrap import dedent
from typing import Any

import regex
from dateutil.parser import isoparse
from PIL import Image, ImageDraw, ImageFont
from PIL.ImageFont import FreeTypeFont
from PIL.ImageFont import ImageFont as PILImageFont

from retrain_pipelines.utils.file_utils import read_text_file, write_text_file
from retrain_pipelines.utils.s3_utils import is_s3_path, parse_s3_uri
from retrain_pipelines.utils.wsl_utils import (
    is_windows_path,
    is_wsl,
    windows_to_wsl_path,
)

# conditional import of the "torch" package
# required for some callables in hp_dict
# (but not necessarily installed
#  on virtual env that do not require it)
if importlib.util.find_spec("torch") is not None:
    import torch  # type: ignore[import-not-found] # noqa: F401

from contextlib import contextmanager

logger = logging.getLogger(__name__)


def strip_ansi_escape_codes(text: str) -> str:
    # Remove ANSI escape codes from text
    ansi_escape = regex.compile(r"\x1b\[[0-9;]*m")
    return ansi_escape.sub("", text)


def rgb_to_rgba(
    rgb_tuple: tuple[int, int, int],
    alpha: float = 1,
) -> str:
    color_str = f"rgba({rgb_tuple[0]},{rgb_tuple[1]},{rgb_tuple[2]},{alpha})"
    return color_str


def hex_to_rgba(
    hex_color: str,
    alpha: float = 1,
) -> str:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        # Convert shorthand hex to full form, e.g., "2a7" => "22aa77"
        hex_color = "".join([c * 2 for c in hex_color])
    r, g, b = [int(hex_color[i : i + 2], 16) for i in (0, 2, 4)]
    return f"rgba({r},{g},{b},{alpha})"


def parse_datetime(value: str) -> datetime:
    dt = isoparse(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@lru_cache(maxsize=128)
def get_text_pixel_width(
    text: str,
    font_name: str,
    font_size: int,
) -> int:
    img = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(img)

    try:
        font: FreeTypeFont | PILImageFont = ImageFont.truetype(font_name, font_size)
    except Exception:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _get_local_module_path(module_dir: str, module_filename: str) -> str:
    """
    Return a local filesystem path for a python module.

    If the provided directory is an S3 URI, the module
    is downloaded to a temporary local file first.
    This is necessary because the consumers of this method
    (by calling e.g., ``importlib.util.spec_from_file_location``) require
    a local filesystem path and cannot load directly from an S3 URI.
    """
    if is_s3_path(module_dir):
        src_code = read_text_file(module_dir, [module_filename])
        tmp_file = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
        tmp_file.write(src_code)
        tmp_file.close()
        return tmp_file.name
    else:
        return os.path.realpath(os.path.join(module_dir, module_filename))


def _load_and_get_function(
    module_path: str, qualified_module_name: str, function_name: str
) -> Callable[..., Any]:
    """
    Load a python module, and return its "get_html" function.

    That python module can be user-provided
    (path given through the pipeline
     "pipeline_card_module_dir" parameter)

    Parameters
    ----------
    module_path : str
        the full path to the source
        python module (.py) file
    qualified_module_name : str
        the module full qualified name
        to be set.
    function_name : str
        the (non-qualified/short)*
        function name.

    Returns
    -------
    callable
    """
    # Load the module from the file path
    spec = importlib.util.spec_from_file_location(qualified_module_name, module_path)
    if spec is None:
        raise ImportError(f"Cannot load spec for module '{qualified_module_name}'")
    if spec.loader is None:
        raise ImportError(f"Module '{qualified_module_name}' has no loader")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Get the function
    if hasattr(module, function_name):
        function = getattr(module, function_name)
    else:
        raise AttributeError(
            "Function 'get_html' not found" + f"in module '{qualified_module_name}'"
        )

    # Create a proxy module
    proxy_module = type(sys)(qualified_module_name)
    sys.modules[qualified_module_name] = proxy_module

    # Assign the function to the proxy module
    setattr(proxy_module, function_name, function)

    # function is fully qualified
    # import inspect
    # logger.debug(inspect.getmodule(function))

    return function


def get_get_dataset_readme_content(pipeline_card_module_dir: str) -> Callable[..., Any]:
    """
    Load the "dataset_readme" module, return its "get_dataset_readme_content" function.

    That python module can be user-provided
    (path given through the pipeline
     "pipeline_card_module_dir" parameter)
    """
    pipeline_card_module_path = _get_local_module_path(
        pipeline_card_module_dir, "dataset_readme.py"
    )

    get_dataset_readme_content = _load_and_get_function(
        pipeline_card_module_path,
        "retrain_pipelines.pipeline_card." + f"{os.getenv('retrain_pipeline_type')}.dataset_readme",
        "get_dataset_readme_content",
    )

    return get_dataset_readme_content


def get_get_model_readme_content(pipeline_card_module_dir: str) -> Callable[..., Any]:
    """
    Load the "model_readme" module, return its "get_model_readme_content" function.

    That python module can be user-provided
    (path given through the pipeline
     "pipeline_card_module_dir" parameter)
    """
    pipeline_card_module_path = _get_local_module_path(pipeline_card_module_dir, "model_readme.py")

    get_model_readme_content = _load_and_get_function(
        pipeline_card_module_path,
        "retrain_pipelines.pipeline_card." + f"{os.getenv('retrain_pipeline_type')}.dataset_readme",
        "get_model_readme_content",
    )

    return get_model_readme_content


def get_get_html(pipeline_card_module_dir: str) -> Callable[..., Any]:
    """
    Load the "pipeline_card" module, return its "get_html" function.

    That python module can be user-provided
    (path given through the pipeline
     "pipeline_card_module_dir" parameter)
    """
    pipeline_card_module_path = _get_local_module_path(pipeline_card_module_dir, "pipeline_card.py")

    get_html = _load_and_get_function(
        pipeline_card_module_path,
        "retrain_pipelines.pipeline_card." + f"{os.getenv('retrain_pipeline_type')}.pipeline_card",
        "get_html",
    )

    return get_html


def get_preprocess_data_fct(preprocess_module_dir: str) -> Callable[..., Any]:
    """
    Load the "preprocessing" module, return its "preprocess_data_fct" function.

    That python module can be user-provided
    (path given through the pipeline
     "preprocess_module_dir" parameter).
    """
    preprocessing_module_path = _get_local_module_path(preprocess_module_dir, "preprocessing.py")

    preprocess_data_fct = _load_and_get_function(
        preprocessing_module_path,
        "retrain_pipelines.model." + f"{os.getenv('retrain_pipeline_type')}.preprocessing",
        "preprocess_data_fct",
    )

    return preprocess_data_fct


def _create_requirements_from_conda(
    target_dir: str,
    exclude: list[str] | None = None,
):
    """
    Create the requirments.txt file.

    Parameters
    ----------
    target_dir : str
        Where the "requirements.txt" file
        shall be placed.
    exclude : list[str]
        Regex patterns for names of
        packages to be excluded
        from the resulting file
        if present in the active environement.
    """
    """
    Tried other (more straightforward) ways to do it,
    none didn't mess with version numbers
    so "pip install -n requirments.txt"
    succeeds in satisfying them all.
    Recall how pip and conda don't co-exist nicely..
    """

    ######################
    #  conda list freeze #
    ######################
    # retrieve exhaustive list of installed packages
    # on the active conda virtual environment
    # the ones installed via "conda"
    # and the ones installed via "pip"
    result = subprocess.run(
        ["conda", "list", "-n", os.path.basename(sys.prefix), "--export"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.debug(f"Error running command: {result.stderr}")
        return

    # store entries as {package: version} key/value paris
    lines = result.stdout.splitlines()
    conda_env_packages = {}

    for line in lines:
        if "=" in line:
            line_splits = line.split("=")
            package_name = line_splits[0]
            if "pytorch" == package_name:
                package_name = "torch"
            elif "pytorch-tabnet" == package_name:
                package_name = "pytorch_tabnet"
            conda_env_packages[package_name] = line_splits[1]
    ######################

    ######################
    #   pip list freeze  #
    ######################
    # pip freeze on the active virtual environment
    # we need to truncate long version-numbering
    # such as "1.13.1.post200" or "0.11.1b20240718"
    pip_freeze = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format", "freeze"], capture_output=True, text=True
    )
    pip_freeze_output_lines = pip_freeze.stdout.splitlines()

    # fix the package version-numbering issue
    updated_packages = []
    exclude = exclude or []
    for line in pip_freeze_output_lines:
        if "==" in line:
            pkg_name, pip_version = line.split("==")
            if any(regex.fullmatch(pattern, pkg_name) for pattern in exclude):
                logger.info(f"excluding package '{pkg_name}' " + "from generated requirements.txt")
                continue
            if pkg_name in conda_env_packages:
                # package-name present in both conda and pip lists
                conda_version = conda_env_packages[pkg_name]

                # Extract major and minor versions for comparison
                pip_major_minor = ".".join(pip_version.split(".")[:2])
                conda_major_minor = ".".join(conda_version.split(".")[:2])

                # Swap versions if both major and minor versions match
                if pip_major_minor == conda_major_minor:
                    updated_packages.append(f"{pkg_name}=={conda_version}")
                else:
                    updated_packages.append(line)
            else:
                updated_packages.append(line)
    ######################

    ######################
    #  requirements.txt  #
    ######################
    write_text_file(
        target_dir,
        ["requirements.txt"],
        "\n".join(updated_packages),
    )
    ######################


def _create_requirements_from_pip(
    target_dir: str,
    exclude: list[str] | None = None,
):
    """
    Create the requirments.txt file.

    Parameters
    ----------
    target_dir : str
        Where the "requirements.txt" file
        shall be placed.
    exclude : list[str]
        Regex patterns for names of
        packages to be excluded
        from the resulting file
        if present in the active environement.
    """
    python_executable = sys.executable
    command = [python_executable, "-m", "pip", "freeze"]
    result = subprocess.run(command, capture_output=True, text=True)
    entries = result.stdout.splitlines()
    exclude = exclude or []
    filtered_entries = [
        entry
        for entry in entries
        if not any(
            regex.fullmatch(pattern, regex.split(r"(==| @ )", entry)[0]) for pattern in exclude
        )
    ]
    write_text_file(
        target_dir,
        ["requirements.txt"],
        "\n".join(filtered_entries) + "\n",
    )


def create_requirements(
    target_dir: str,
    exclude: list[str] | None = None,
):
    """
    Create the requirments.txt file.

    Parameters
    ----------
    target_dir : str
        Where the "requirements.txt" file
        shall be placed.
    exclude : list[str]
        Regex patterns for names of
        packages to be excluded
        from the resulting file
        if present in the active environement.
    """
    # Check for Conda environment
    if is_conda_env():
        _create_requirements_from_conda(target_dir, exclude)
    else:
        _create_requirements_from_pip(target_dir, exclude)


def _dict_list_get_combinations(param_dict: dict) -> list:
    """
    Return list of dicts.

    Each of those dicts represents one combination
    of sets of key/value.

    Parameters
    ----------
    param_dict : dict
        dictionnary whose values
        all are lists (of various length)

    Returns
    -------
    list[dict]
        all possible combinations of
        dicts with key/value possible
        (where all keys are preserved).

    Examples
    --------
    >>> _dict_list_get_combinations({"a": [1, 2], "b": [3]})
    ... # return the folowwing :
    ... [
    ...     {"a": 1, "b": 3},
    ...     {"a": 2, "b": 3}
    ... ]
    """
    # Recursively generate combinations
    keys, values = zip(*param_dict.items(), strict=False)
    sub_combinations = []
    for combination in itertools.product(*values):
        combo_dict = dict(zip(keys, combination, strict=False))
        # Evaluate 'optimizer_fn' and/or 'scheduler_fn'
        # if it exists in the current dictionary
        if "optimizer_fn" in combo_dict:
            combo_dict["optimizer_fn"] = eval(combo_dict["optimizer_fn"])
        if "scheduler_fn" in combo_dict:
            combo_dict["scheduler_fn"] = eval(combo_dict["scheduler_fn"])
        sub_combinations.append(combo_dict)
    return sub_combinations


def dict_dict_list_get_all_combinations(nested_dict: dict) -> list:
    """
    Return list of dict (of nested dict).

    Each of those dicts represents one combination
    of sets of key/key/value.

    Parameters
    ----------
    nested_dict : dict
        1-level nested dictionary
        where nested dictionaries
        are of the form "dict of list".

    Returns
    -------
    list[dict[dict]]
        all possible combinations of
        dicts with key/key/value possible
        (where all keys are preserved).

    Examples
    --------
    >>> dict_dict_list_get_all_combinations(
    ...     {"AA": {"a": [1, 2], "b": [3]}, "BB" {"d": [4]}
    ... )
    ... # return the folowwing :
    ... [
    ...     {"AA": {"a": 1, "b": 3}, "BB" {"d": 4},
    ...     {"AA": {"a": 2, "b": 3}, "BB" {"d": 4}
    ... ]
    """
    # Generate combinations for each sub-dictionary
    sub_combinations = {
        key: _dict_list_get_combinations(value) for key, value in nested_dict.items()
    }
    # Cartesian product of the combinations of the sub-dictionaries
    all_combinations = [
        {key: combo for key, combo in zip(sub_combinations.keys(), value, strict=False)}
        for value in itertools.product(*sub_combinations.values())
    ]

    return all_combinations


def flatten_dict(dict_: dict, callable_to_name: bool = False, parent_key: str = ""):
    """
    Recursive flatten of nested dictionnaries.

    Joins keys with "_" separator.

    If callable_to_name is True,
    callables are replaced with their names.

    Example usage:
        - {"AA": {"a0": 1, "a1": 2},
           "BB": {"b0": 0, "b1": 4, "b2": 10.0}}
          gives
          {"AA_a0": 1, "AA_a1": 2,
           "BB_b0": 0, "BB_b1": 4, "BB_b2": 10.0}
    """
    items = {}
    for k, v in dict_.items():
        new_key = f"{parent_key}_{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, callable_to_name, new_key))
        else:
            if callable_to_name:
                if callable(v):
                    v = v.__name__
                elif isinstance(v, list):
                    v = [
                        eval(elmt).__name__
                        if (isinstance(elmt, str) and callable(eval(elmt)))
                        else elmt
                        for elmt in v
                    ]
            items[new_key] = v

    return items


def system_has_conda() -> bool:
    try:
        # Try to run 'conda --version'
        subprocess.run(
            ["conda", "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        return True  # 'conda' is present
    except Exception:
        # FileNotFoundError or subprocess.CalledProcessError
        # or whatever if the above fails (for whatever reason)
        return False  # 'conda' is absent


def is_conda_env() -> bool:
    """Return whether current python environment is a conda virtual one."""
    conda_env = os.environ.get("CONDA_PREFIX")

    if not conda_env:
        return False

    return sys.prefix.startswith(conda_env)


def venv_as_conda(venv_path, conda_env_name):
    """
    Duplicate current venv as a conda env.

    (typical use case is MLserver conda.pack
     on the current (non-conda) virtual environment).
    """
    """
    Note: requires a conda install (e.g. miniforge).
    """

    # retrieve python version
    python_executable = os.path.join(venv_path, "bin", "python")
    python_version = (
        subprocess.check_output([python_executable, "--version"]).decode().strip().split()[1]
    )
    # create new conda env
    subprocess.run(
        ["conda", "create", "-n", conda_env_name, f"python={python_version}", "--yes"], check=True
    )
    # list dependencies
    requirements_path = os.path.join(tempfile.gettempdir(), "requirements.txt")
    # ~/venv_root/metaflow_venv/bin/pip freeze
    # /home/organization/miniforge3/envs/_metaflow_venv/bin/pip freeze
    subprocess.run(
        [os.path.join(venv_path, "bin", "pip"), "freeze"],
        stdout=open(requirements_path, "w"),
        check=True,
    )
    # install into the new conda env
    install_cmd = dedent(f"""
    bash -c "
    source $(conda info --base)/etc/profile.d/conda.sh && \
    conda activate {conda_env_name} && \
    $(conda info --base)/envs/{conda_env_name}/bin/python -m \
        pip install -r {requirements_path}
    "
    """)
    logger.info(install_cmd)
    subprocess.run(install_cmd, shell=True, check=True)


@lru_cache
def in_notebook():
    """Return whether current python interpreter is of a notebook kernel.

    (Jupyter, Kaggle, Colab, etc.).
    """
    try:
        from IPython import get_ipython

        _notebook_kernel = get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        _notebook_kernel = False

    logger.debug(f"in_notebook : {_notebook_kernel}")
    return _notebook_kernel


def grant_read_access(file_path: str):
    """
    Set read access to all users.

    Parameters
    ----------
    file_path : str
        file fullname.
    """
    if is_s3_path(file_path):
        # S3 objects don't support local POSIX permissions.
        # Access control is managed via bucket policies / IAM.
        return

    # Get the current file permissions
    current_permissions = stat.S_IMODE(os.lstat(file_path).st_mode)
    # Add read permission for all users
    new_permissions = current_permissions | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
    # Set the new permissions on the file
    os.chmod(file_path, new_permissions)


@contextmanager
def tmp_os_environ(env_updates: dict):
    """
    Context to execute code snipet within an OS environment.

    With specific set of variables.

    Parameters
    ----------
    env_updates : dict
        env_var/env_var_value pairs

    Examples
    --------
    >>> with tmp_os_environ({'TITI': 'toto'}):
    ...     print(os.environ['TITI'])
    ... print(os.environ['TITI'])
    """
    old_environ = dict(os.environ)
    os.environ.update(env_updates)
    yield
    os.environ.clear()
    os.environ.update(old_environ)


def as_env_var(env_var_value: Any, env_var_name: str, env: _Environ = os.environ) -> None:
    """Format formatting to (dict) object as string, set to env-var."""
    if isinstance(env_var_value, dict):
        env[env_var_name] = (
            str(json.dumps(dedent(f"""{env_var_value}"""))).replace("'", '"').strip('"')
        )
    else:
        env[env_var_name] = env_var_value


# WebBrowser OPEN on TTY #########################################################################


class NoDesktopEnvException(Exception):
    """Exception raised when no desktop environment (GUI) is detected."""

    pass


def assert_linux_is_desktop_environment() -> None:
    """Assert whether or not the host OS has a GUI.

    Raises
    ------
        NoDesktopEnvException: If no desktop environment variables are found.
    """
    # Check common environment variables related to Linux DE presence
    de_vars = ["XDG_SESSION_TYPE", "DESKTOP_SESSION", "DISPLAY"]

    for var in de_vars:
        if os.getenv(var):
            # If any variable is found, we have a desktop environment
            return

    # If the loop completes without returning, no DE was found
    raise NoDesktopEnvException("No desktop environment detected. This operation requires a GUI.")


def webbrowser_open(file_fullnames: list, verbose: bool = False) -> bool:
    """Open local file in OS default web-browser.

    Supports MacOS, native Linux and WSL.

    Parameters
    ----------
    file_fullnames : list[str]
        path to the file(s), the last of which will actually be opened.
    verbose : bool
        whether or not local tmp file path shall be logged.

    Returns
    -------
    bool
        success/failure

    Raises
    ------
        NoDesktopEnvException: If on Linux with no desktop environment.
        ValueError: If on WSL and Windows %TEMP% is not accessible.

    Notes
    -----
    - Opens the last entry of the provided list of file_fullnames.
    For prior entries, it copies them to the same root directory
    (for offline hyperlinking ease).
    - Assumes all files are reachable on the calling machine at this point
    (shall have been ensured, e.g. when call on paths retrieved by
    ``_pipeline_card_paths``).
    """
    system = platform.system()
    on_wsl = system == "Linux" and is_wsl()

    if system == "Linux" and not on_wsl:
        # Linux, no desktop, raises on failure ;
        # headless native Linux (server distro, for instance)
        assert_linux_is_desktop_environment()

    if on_wsl:
        # WSL
        import ntpath

        win_tmp_dir = subprocess.check_output("cmd.exe /c echo %TEMP%", shell=True).decode().strip()
        wsl_tmp_dir = windows_to_wsl_path(win_tmp_dir)
        if not os.path.isdir(wsl_tmp_dir):
            raise ValueError(
                f"Windows %TEMP% ('{win_tmp_dir}') is not accessible via WSL. "
                "Ensure the target drive is mounted "
                "(e.g., verify '[automount] enabled=true' in /etc/wsl.conf)."
            )
        tmp_dir = win_tmp_dir
        path_module: types.ModuleType = ntpath
    else:
        # MacOS or native Linux
        tmp_dir = tempfile.gettempdir()
        path_module = os.path

    # pipeline_card
    tmp_file_basename = (
        f"{path_module.splitext(path_module.basename(file_fullnames[-1]))[0]}"
        f"__{path_module.basename(path_module.dirname(file_fullnames[-1]))}"
        f"{path_module.splitext(path_module.basename(file_fullnames[-1]))[1]}"
    )
    tmp_file_path = path_module.join(tmp_dir, tmp_file_basename)

    if on_wsl:
        target_local_path = windows_to_wsl_path(tmp_file_path)
    else:
        target_local_path = tmp_file_path

    src = file_fullnames[-1]
    if is_s3_path(src):
        import boto3

        bucket, key = parse_s3_uri(src)
        if key.endswith("/"):
            key = key.rstrip("/")
        boto3.client("s3").download_file(bucket, key, target_local_path)
    else:
        src_local = windows_to_wsl_path(src) if on_wsl and is_windows_path(src) else src
        shutil.copy2(src_local, target_local_path)

    if verbose:
        logger.info(target_local_path)

    # potential "prior_blessed" pipeline_card(s)
    for i, prior_file in enumerate(file_fullnames[:-1]):
        _tmp_file_basename = ("_" * (i + 1)) + tmp_file_basename
        _tmp_file_path = path_module.join(tmp_dir, _tmp_file_basename)

        if on_wsl:
            _target_local_path = windows_to_wsl_path(_tmp_file_path)
        else:
            _target_local_path = _tmp_file_path

        if is_s3_path(prior_file):
            import boto3

            _bucket, _key = parse_s3_uri(prior_file)
            if _key.endswith("/"):
                _key = _key.rstrip("/")
            boto3.client("s3").download_file(_bucket, _key, _target_local_path)
        else:
            _src_local = (
                windows_to_wsl_path(prior_file)
                if on_wsl and is_windows_path(prior_file)
                else prior_file
            )
            shutil.copy2(_src_local, _target_local_path)

        if verbose:
            logger.info(_target_local_path)

    # actual webbrowser open
    if on_wsl:
        _ = webbrowser.open(f"file:///{tmp_file_path}", new=2)
    else:
        _ = webbrowser.open(f"file://{tmp_file_path}", new=2)

    return True


###################################################################################################
