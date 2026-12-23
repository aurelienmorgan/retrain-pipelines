import os
import logging

from typing import List, Union

from retrain_pipelines.dag_engine.core import (
    TaskPayload,
    task,
    parallel_task,
    dag,
    DagParam,
    ctx,
)
from retrain_pipelines.dag_engine.runtime import execute


logger = logging.getLogger(__name__)


# ---- Example: params-driven sub-DAGing ----


@task
def start():
    print(f"execution param `input_param`: {ctx.input_param}")
    # pass the param iterator as input to following parallel task
    # (length drives number of branches)
    return ctx.input_param


@parallel_task
def parallel(payload: TaskPayload):
    logger.info(f"payload: {payload}")
    return [payload * 10 + i for i in range(2)]


def matrix_sum_cols(matrix: List[List[Union[int, float]]]):
    result = [sum(col) for col in zip(*matrix)]
    logger.info(f"\[merge] result: {result}")
    return result


@task(merge_func=matrix_sum_cols)
def merge(payload: TaskPayload):
    result = list(map(lambda x: x * 2, payload))
    logger.info(f"result: {result}")
    return result


@task
def end(payload: TaskPayload):
    return payload


@dag
def retrain_pipeline():
    """A simple sample pipeline to showcase params-driven sub-DAGing"""

    # Declare DAG parameters (will be used in tasks via ctx)
    input_param = DagParam(
        description="the iterator, input to sub-DAG branches", default=[1, 2]
    )

    # Compose the DAG using operator overloading (>>)
    return start >> parallel >> merge >> end


if __name__ == "__main__":
    print(retrain_pipeline.help())  # help string (parameters definitions and defaults)

    final_result, context_dump = execute(retrain_pipeline)
    assert [60, 64] == final_result
    print(
        f"execution {context_dump['exec_id']} - "
        + f"{context_dump['pipeline_name']} - final result : {final_result}"
    )
