import os

from typing import List, Union

from retrain_pipelines.dag_engine.core import (
    TaskPayload,
    task,
    parallel_task,
    dag,
    UiCss,
)
from retrain_pipelines.dag_engine.runtime import execute
from retrain_pipelines.dag_engine.renderer import render_svg


# ---- Example: 3-levels Nested Parallelism and Merging ----


@task
def start():
    """Root task: produces a list of numbers."""

    # Do whatever you want
    # e.g. you could handle pipeline parameters here
    import time

    time.sleep(3)  ### DEBUG - DELETE ###

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [1, 3]


@parallel_task
def outer_parallel(payload: TaskPayload):
    """For input x, produce a list for inner parallelism.

    (x being item of position ``rank`` in the preceding iterator)
    Given payload["start"] = x, returns [x * 10, x * 10 + 1]."""

    # Do whatever you want

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [payload["start"] * 10 + i for i in range(2)]


@parallel_task
def inner_parallel(payload: TaskPayload):
    """For input y, returns a list containing
    the result of doubling that value,
    repeated in a 2D list."""

    # Do whatever you want

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [payload["outer_parallel"] * 2 for j in range(2)]


@parallel_task
def inner_inner_parallel(payload: TaskPayload):
    """For each input, returns a list containing
    the result of doubling that value,
    repeated in a 2D list."""

    # Do whatever you want

    # import time ; start_time = time.time()
    # while time.time() - start_time < 10:
    # print("titi")
    # time.sleep(1)

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [payload["inner_parallel"] for j in range(2)]


# Preserve hierarchy in merge functions
def matrix_sum_cols(matrix: List[List[Union[int, float]]]):
    """Computes the sum of each column in a 2D matrix
    returning a 1D list of numerics."""
    return [sum(col) for col in zip(*matrix)]


@task(merge_func=matrix_sum_cols)
def merge_inner_inner(payload: TaskPayload):
    """Merge inner_inner parallel results per inner group"""

    # Do whatever you want

    return payload["inner_inner_parallel"]


@task(merge_func=matrix_sum_cols)
def merge_inner(payload: TaskPayload):
    """Merge inner parallel results per outer group"""

    # Do whatever you want

    return payload["merge_inner_inner"]


@task(merge_func=matrix_sum_cols)
def merge_outer(payload: TaskPayload):
    """Merge outer parallel results"""

    # Do whatever you want

    return payload["merge_inner"]


@task
def end(payload: TaskPayload):
    # Since the herein task only has 1 direct parent =>
    assert payload["merge_outer"] == payload.get("merge_outer") == payload

    assert payload == [328, 328]
    return None


@dag(ui_css=UiCss(background="#002fff", color="#99ff00"))
def retrain_pipeline():
    """3-levels deep nested sub-DAGing."""
    # Compose the DAG using operator overloading (>>)
    return (
        start
        >> outer_parallel
        >> inner_parallel
        >> inner_inner_parallel
        >> merge_inner_inner
        >> merge_inner
        >> merge_outer
        >> end
    )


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
    import json

    print("context_dump : " + json.dumps(context_dump, indent=4))
    print(f"DAG SVG written to {svg_fullname}")
