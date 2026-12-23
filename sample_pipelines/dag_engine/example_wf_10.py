import os
import logging

from typing import List, Union

from retrain_pipelines.dag_engine.core import (
    TaskPayload,
    task,
    parallel_task,
    dag,
    UiCss,
    ctx,
)
from retrain_pipelines.dag_engine.runtime import execute
from retrain_pipelines.dag_engine.renderer import render_svg


logger = logging.getLogger(__name__)


# ---- Example: Parallelism and Merging with intermediary inline tasks and branch context updates ----


@task
def start():
    """Root task: produces a list of numbers."""

    # Do whatever you want
    # e.g. you could handle pipeline parameters here
    # (input validation, etc.)

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [1, 3]


@parallel_task
def parallel(payload: TaskPayload):
    """For the input x, produce a list.

    (x being item of position ``rank`` in the preceding iterator)
    Given payload["start"] = x, returns [x * 10, x * 10 + 1]."""

    # Do whatever you want
    import time

    time.sleep(3)  # DEBUG  -  DELETE

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [payload["start"] * 10 + i for i in range(2)]


def add_context_entry(
    entry_name: str, rank: List[int], entry_value: str
) -> None:
    """Convenience method to add to DAG execution context

    from inner split-lines.
    """
    if not getattr(ctx, entry_name):
        setattr(ctx, entry_name, {})

    getattr(ctx, entry_name)[str(rank)] = entry_value


@task
def inline1(payload: TaskPayload, task_id: int, rank: List[int]):
    """A simple task, gets executed inline in parallel branches, and updating the context.

    Passthrough for its list of int input.
    """
    print(f"payload : {payload}")

    # Do whatever you want
    import time

    time.sleep(2)  # DEBUG  -  DELETE

    ################################
    # Access DAG execution-context #
    #      (parameters, etc.)      #
    ################################
    import inspect
    from datetime import datetime, timezone

    add_context_entry(
        entry_name="entry_" + inspect.currentframe().f_code.co_name,
        rank=rank,
        entry_value= str(task_id) + " - " + \
                     str(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
    )
    ################################

    return payload


# Preserve hierarchy in merge functions
def matrix_sum_cols(matrix: List[List[Union[int, float]]]):
    """Computes the sum of each column in a 2D matrix
    returning a 1D list of numerics."""
    return [sum(col) for col in zip(*matrix)]


@task(merge_func=matrix_sum_cols)
def merge(payload: TaskPayload):
    """Merge outer parallel results"""
    logger.info(payload)
    return payload["inline1"]


@task
def inline2(payload: TaskPayload):
    """A simple task, gets executed inline on the main DAG."""
    input = payload["merge"]
    import time

    time.sleep(2)  # DEBUG  -  DELETE

    # Do whatever you want

    return input


@task
def end(payload: TaskPayload):
    # Since the herein task only has 1 direct parent =>
    assert payload["inline2"] == payload.get("inline2") == payload

    assert payload == [40, 42]
    return None


@dag(ui_css=UiCss(background="#e100ff"))
def retrain_pipeline():
    """Parallelism and Merging with intermediary inline tasks and branch context updates."""

    # Compose the DAG using operator overloading (>>)
    return start >> parallel >> inline1 >> merge >> inline2 >> end


if __name__ == "__main__":
    # print(f"to_tasktypes_list : {retrain_pipeline.to_tasktypes_list(serializable=True)}")

    # Render the DAG
    svg_fullname = os.path.realpath(
        os.path.join(os.path.dirname(os.path.realpath(__file__)), "dag.html")
    )
    render_svg(retrain_pipeline, svg_fullname)

    # Run the DAG
    final_result, context_dump = execute(retrain_pipeline, params=None)
    print(
        f"execution {context_dump['exec_id']} - "
        + f"{context_dump['pipeline_name']} - final result : {final_result}"
    )

    assert 2 == len(context_dump["entry_inline1"]) # one value per parallel sub-DAG branch
    import json

    print("context_dump : " + json.dumps(context_dump, indent=4))
    print(f"DAG SVG written to {svg_fullname}")
