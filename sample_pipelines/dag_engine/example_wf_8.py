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


# ---- Example: variation around deep & nested taskgroups ----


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
    """Receives one item from the incoming iterator and returns a 1D list."""

    # Do whatever you want

    #################################
    # Return must be an enumerator, #
    # for following parallel task   #
    # to split/distribute handling. #
    #################################
    return [payload["start"] * 10 + i for i in range(2)]




# snake_head_A  -  BEGIN



@task
def snake_heads_AA(payload: TaskPayload) -> List[int]:
    """Receives a 1D list."""
    print(f"payload : {payload}")

    # Since the herein task only has 1 direct parent =>
    assert payload["outer_parallel"] == payload.get("outer_parallel") == payload

    # Do whatever you want

    return payload


@task
def snake_heads_AB(payload: TaskPayload) -> List[int]:
    """Receives a 1D list."""

    # Since the herein task only has 1 direct parent =>
    assert payload["outer_parallel"] == payload.get("outer_parallel") == payload

    # Do whatever you want

    import time

    start_time = time.time()
    while time.time() - start_time < 10:
        print("titi")
        time.sleep(1)

    result = [x * 2 for x in payload]

    return result


@taskgroup
def snake_heads_A():
    return snake_heads_AA, snake_heads_AB



# snake_head_A  -  END



@task
def inline(payload: TaskPayload) -> List[int]:
    """Receives two 1D lists and concatenates them into one 1D list."""

    # Since the herein task only has more than direct parent =>
    assert payload["snake_heads_AA"] == payload.get("snake_heads_AA") != payload

    # Do whatever you want

    return payload["snake_heads_AA"] + payload["snake_heads_AB"]



@parallel_task
def inner_parallel(payload: TaskPayload):
    """Receives one item from the incoming iterator and returns it unchanged."""
    # Since the herein task only has 1 direct parent =>
    assert payload["inline"] == payload.get("inline") == payload

    return payload



# snake_head_B  -  BEGIN



@task
def snake_head_BA1(payload: TaskPayload) -> List[int]:
    """Receives a single value."""

    # Since the herein task only has 1 direct parent =>
    assert payload["inner_parallel"] == payload.get("inner_parallel") == payload

    # Do whatever you want

    return payload


@task
def snake_head_BA2(payload: TaskPayload) -> List[int]:
    """Receives a single value."""

    # Since the herein task only has 1 direct parent =>
    assert payload["inner_parallel"] == payload.get("inner_parallel") == payload

    # Do whatever you want

    import time

    start_time = time.time()
    while time.time() - start_time < 10:
        print("titi")
        time.sleep(1)

    return 2 * payload


@taskgroup
def snake_heads_BA():
    """Group of tasks with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_head_BA1, snake_head_BA2

@task
def snake_head_BB1(payload: TaskPayload) -> List[int]:
    """Receives a single value."""
    print(f"payload : {payload}")

    # Since the herein task only has 1 direct parent =>
    assert payload["inner_parallel"] == payload.get("inner_parallel") == payload

    # Do whatever you want

    return payload


@task
def snake_head_BB2(payload: TaskPayload) -> List[int]:
    """Receives a single value."""

    # Since the herein task only has 1 direct parent =>
    assert payload["inner_parallel"] == payload.get("inner_parallel") == payload

    # Do whatever you want

    import time

    start_time = time.time()
    while time.time() - start_time < 10:
        print("titi")
        time.sleep(1)

    return 3 * payload


@taskgroup
def snake_heads_BB():
    """Group of tasks with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_head_BB1, snake_head_BB2


@task
def standalone_B(payload: TaskPayload) -> List[int]:
    """Receives a single value. Passthrough."""
    return payload


@taskgroup
def snake_heads_B():
    """Group of tasks with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_heads_BA, standalone_B, snake_heads_BB



# snake_head_B  -  END



@task
def inner_standalone(payload: TaskPayload, task_id: int, rank: list[int]):
    """Receives task results (all single value) and returns a 1D list.
    
    Order is that of the tasks inside their common TaskGroup."""

    print(f"payload : {payload}")

    columns = payload.keys()
    result_list = [
        (payload[key][0] if isinstance(payload[key], list) else payload[key]) or 0
        for key in columns
    ]

    print(f"result_list : {result_list}")
    assert result_list == [result_list[0] * f for f in (1, 2, 1, 1, 3)]

    return result_list


def matrix_sum_cols(matrix: List[List[Union[int, float]]]):
    """Receives a 2D matrix and returns a 1D list containing the sum of each column."""
    print(f"matrix : {matrix}")
    return [sum(col) for col in zip(*matrix)]


@task(merge_func=matrix_sum_cols)
def merge_inner(payload: TaskPayload):
    """Merges a 2D matrix of inner-parallel results into a 1D list by summing each column."""

    print(f"payload : {payload}")

    # Do whatever you want

    return payload


@task(merge_func=matrix_sum_cols)
def merge_outer(payload: TaskPayload):
    """Merges a 2D matrix of outer-parallel results into a 1D list by summing each column."""

    print(f"payload : {payload}")

    # Do whatever you want

    return payload



# snake_head_C  -  BEGIN


@task
def snake_head_CA1(payload: TaskPayload) -> List[int]:
    """Receives a 1D list."""

    # Since the herein task only has 1 direct parent =>
    assert payload["merge_outer"] == payload.get("merge_outer") == payload

    # Do whatever you want

    return payload


@task
def snake_head_CA2(payload: TaskPayload) -> List[int]:
    """Receives a 1D list."""

    # Since the herein task only has 1 direct parent =>
    assert payload["merge_outer"] == payload.get("merge_outer") == payload

    # Do whatever you want

    import time

    start_time = time.time()
    while time.time() - start_time < 10:
        print("titi")
        time.sleep(1)

    result = [x * 2 for x in payload]

    return result


@taskgroup
def snake_heads_CA():
    """Group of tasks with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_head_CA1, snake_head_CA2

@task
def snake_head_CB1(payload: TaskPayload, task_id: int, rank: list[int]) -> List[int]:
    """Receives a 1D list.
    Has optional named arguments task_id & rank
    automatically populated at runtime,
    during DAG execution."""

    # Since the herein task only has 1 direct parent =>
    assert payload["merge_outer"] == payload.get("merge_outer") == payload

    # Do whatever you want

    return payload


@task
def snake_head_CB2(payload: TaskPayload) -> List[int]:
    """Receives a 1D list."""

    # Since the herein task only has 1 direct parent =>
    assert payload["merge_outer"] == payload.get("merge_outer") == payload

    # Do whatever you want

    import time

    start_time = time.time()
    while time.time() - start_time < 10:
        print("titi")
        time.sleep(1)

    result = [x * 2 for x in payload]

    return result


@taskgroup
def snake_heads_CB():
    """Group of tasks with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_head_CB1, snake_head_CB2


@taskgroup
def snake_heads_C():
    """Group of taskgroups with different processing logics
    that are to be run independently,
    in parallel, on the same set of inputs.
    Note that the downward task(s) will have to
    await for all of those to complete before they can start."""
    return snake_heads_CA, snake_heads_CB



# snake_head_C  -  END



@task
def end(payload: TaskPayload):

    print(f"payload : {payload}")

    assert payload['snake_head_CA2'] == [2 * v for v in payload['snake_head_CA1']], \
           "CA2 != 2*CA1"
    assert payload['snake_head_CB1'] == payload['snake_head_CA1'], \
           "CB1 != CA1"
    assert payload['snake_head_CB2'] == payload['snake_head_CA2'], \
           "CB2 != CA2"
    for key, result_list in payload.items():
        assert result_list == [result_list[0] * f for f in (1, 2, 1, 1, 3)], key

    return None



@dag(ui_css=UiCss(background="#7b9c3b"))
def retrain_pipeline():
    """variation around deep & nested taskgroups."""
    # Compose the DAG using operator overloading (>>)
    return (
        start >> outer_parallel >> snake_heads_A >> inline >>
        inner_parallel >> snake_heads_B >> inner_standalone >>
        merge_inner >> merge_outer >> snake_heads_C >> end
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
