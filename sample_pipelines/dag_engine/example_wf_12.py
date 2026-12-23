import os

from typing import List, Union

from retrain_pipelines.dag_engine.core import (
    TaskPayload,
    task,
    taskgroup,
    parallel_task,
    dag,
    UiCss,
)
from retrain_pipelines.dag_engine.runtime import execute
from retrain_pipelines.dag_engine.renderer import render_svg


# ---- Example: Parallelism and Merging, followed by TaskGroup ----


@task
def start():
    """Root task: produces a list of numbers."""

    # Do whatever you want
    import time

    time.sleep(3)  ### DEBUG - DELETE ###

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [1, 2, 3, 4, 5, 6]


@parallel_task
def parallel(payload: TaskPayload):
    """For each input of the incoming iterator,

    produce a collection of task instances,
    on per parallel ``rank``."""
    # Since the herein task only has 1 direct parent =>
    assert payload["start"] == payload.get("start") == payload

    return [payload * 10 + i for i in range(2)]


def matrix_sum_cols(matrix: List[List[Union[int, float]]]):
    """Computes the sum of each column in a 2D matrix
    returning a 1D list of numerics."""

    return [sum(col) for col in zip(*matrix)]


@task(merge_func=matrix_sum_cols)
def merge(payload: TaskPayload):
    """Input is the merged results of parallel prior task."""
    # Since the herein task only has 1 direct parent =>
    assert payload["parallel"] == payload.get("parallel") == payload

    # Do whatever you want for further custom processing
    # on the aggregated result here, e.g.:
    result = list(map(lambda x: x * 2, payload))

    return result


@task
def snake_head_1(payload: TaskPayload):
    print(f"payload : {payload}")

    # Since the herein task only has 1 direct parent =>
    assert payload["merge"] == payload.get("merge") == payload

    # Do whatever you want

    return sum(payload["merge"])


@task
def snake_head_2(payload: TaskPayload):
    print(f"payload : {payload}")

    # Do whatever you want

    return sum(payload["merge"])


@taskgroup
def snake_heads():
    """Group of tasks with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_head_2, snake_head_1


@task
def end(payload: TaskPayload):
    """passthrough"""

    return payload


@dag(ui_css=UiCss(background="#ccc", color="#fff333", border="#fff333"))
def retrain_pipeline():
    """TaskGroup follows sub-DAG."""

    # Compose the DAG using operator overloading (>>)
    return start >> parallel >> merge >> snake_heads >> end


if __name__ == "__main__":
    # print(f"to_tasktypes_list : {retrain_pipeline.to_tasktypes_list(serializable=True)}")
    # Render the DAG
    svg_fullname = os.path.realpath(
        os.path.join(os.path.dirname(os.path.realpath(__file__)), "dag.html")
    )
    render_svg(retrain_pipeline, svg_fullname)

    print(retrain_pipeline.help())  # DAG help string

    final_result, context_dump = execute(retrain_pipeline, params={})
    print(
        f"execution {context_dump['exec_id']} - "
        + f"{context_dump['pipeline_name']} - final result : {final_result}"
    )
    print(f"DAG SVG written to {svg_fullname}")
    assert 852 == final_result["snake_head_2"] == final_result["snake_head_1"]
