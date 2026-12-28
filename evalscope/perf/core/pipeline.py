import asyncio
from typing import TYPE_CHECKING, Any, Coroutine, Optional, Tuple

from evalscope.perf.arguments import Arguments
from evalscope.perf.core.metrics_consumer import statistic_benchmark_metric
from evalscope.perf.core.monitor import collect_exporter_metrics
from evalscope.utils.asyncio_runtime import cancel_and_wait
from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.perf.core.trace_router import TraceRouter
    from evalscope.perf.plugin.api.base import ApiPluginBase
    from evalscope.perf.utils.benchmark_util import MetricsAccumulator
    from evalscope.perf.utils.trace_metrics import TraceLevelSummary
    from evalscope.perf.utils.workload_timeline import WorkloadTimeline

logger = get_logger()


async def run_benchmark_pipeline(
    producer: Coroutine[Any, Any, None],
    benchmark_data_queue: asyncio.Queue,
    args: Arguments,
    api_plugin: 'ApiPluginBase | TraceRouter',
) -> Tuple['MetricsAccumulator', 'TraceLevelSummary', 'WorkloadTimeline', str]:
    """Run one producer and its metrics consumer with coordinated cleanup."""
    completed_event = asyncio.Event()
    monitor_task = (
        asyncio.create_task(collect_exporter_metrics(args.monitor, args.outputs_dir))
        if args.monitor is not None
        else None
    )
    producer_task = asyncio.create_task(producer)
    consumer_task = asyncio.create_task(
        statistic_benchmark_metric(benchmark_data_queue, args, api_plugin, completed_event)
    )
    drain_task: Optional[asyncio.Task[None]] = None

    try:
        done, _ = await asyncio.wait((producer_task, consumer_task), return_when=asyncio.FIRST_COMPLETED)
        if consumer_task in done:
            await consumer_task
            raise RuntimeError('Metrics consumer exited before request production completed.')

        await producer_task
        drain_task = asyncio.create_task(benchmark_data_queue.join())
        done, _ = await asyncio.wait((drain_task, consumer_task), return_when=asyncio.FIRST_COMPLETED)
        if consumer_task in done:
            await consumer_task
            raise RuntimeError('Metrics consumer exited before the result queue was drained.')

        await drain_task
        completed_event.set()
        return await consumer_task
    finally:
        completed_event.set()
        tasks = [producer_task, consumer_task]
        if drain_task is not None:
            tasks.append(drain_task)
        if monitor_task is not None:
            tasks.append(monitor_task)
        results = await asyncio.gather(*(cancel_and_wait(task) for task in tasks), return_exceptions=True)
        if monitor_task is not None and isinstance(results[-1], Exception):
            logger.warning(f'Exporter monitoring stopped: {type(results[-1]).__name__}')
