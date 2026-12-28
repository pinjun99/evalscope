import argparse
import asyncio
import json
import sqlite3
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Tuple

import pytest
from aiohttp import web

import evalscope.perf.main as perf_main
from evalscope.perf.arguments import Arguments, add_argument
from evalscope.perf.benchmark import run_benchmark
from evalscope.perf.core import monitor, pipeline
from evalscope.perf.core.http_client import AioHttpClient
from evalscope.perf.core.strategies.closed_loop import ClosedLoopStrategy
from evalscope.perf.core.strategies.multi_turn import MultiTurnStrategy
from evalscope.perf.core.strategies.open_loop import OpenLoopStrategy
from evalscope.perf.utils.db_util import get_result_db_path
from evalscope.perf.utils.handler import exception_handler, signal_handler


def _make_args(**kwargs: Any) -> Arguments:
    args = Arguments(model='test-model', api='openai', number=2, parallel=2, rate=-1, **kwargs)
    args.number = 2
    args.parallel = 2
    args.rate = -1
    return args


def test_benchmark_pipelines_own_independent_completion_events(monkeypatch: pytest.MonkeyPatch) -> None:
    completion_events: List[asyncio.Event] = []

    async def fake_consumer(
        queue: asyncio.Queue,
        args: Arguments,
        api_plugin: Any,
        completed_event: asyncio.Event,
    ) -> Tuple[None, None, None, str]:
        completion_events.append(completed_event)
        while not (completed_event.is_set() and queue.empty()):
            try:
                await asyncio.wait_for(queue.get(), timeout=0.01)
            except asyncio.TimeoutError:
                continue
            queue.task_done()
        return None, None, None, ''

    async def run() -> None:
        async def produce(queue: asyncio.Queue) -> None:
            await queue.put(object())

        first_queue: asyncio.Queue = asyncio.Queue()
        second_queue: asyncio.Queue = asyncio.Queue()
        args = _make_args()
        await asyncio.gather(
            pipeline.run_benchmark_pipeline(produce(first_queue), first_queue, args, None),
            pipeline.run_benchmark_pipeline(produce(second_queue), second_queue, args, None),
        )

    monkeypatch.setattr(pipeline, 'statistic_benchmark_metric', fake_consumer)
    asyncio.run(run())

    assert len(completion_events) == 2
    assert completion_events[0] is not completion_events[1]
    assert all(event.is_set() for event in completion_events)


@pytest.mark.parametrize('failure_source', ['producer', 'consumer'])
def test_benchmark_pipeline_propagates_failure_and_cancels_peer(
    monkeypatch: pytest.MonkeyPatch,
    failure_source: str,
) -> None:
    peer_cancelled = asyncio.Event()

    async def consumer(
        queue: asyncio.Queue,
        args: Arguments,
        api_plugin: Any,
        completed_event: asyncio.Event,
    ) -> Tuple[None, None, None, str]:
        if failure_source == 'consumer':
            raise LookupError('consumer failed')
        try:
            await asyncio.Event().wait()
        finally:
            peer_cancelled.set()
        return None, None, None, ''

    async def producer() -> None:
        if failure_source == 'producer':
            raise ValueError('producer failed')
        try:
            await asyncio.Event().wait()
        finally:
            peer_cancelled.set()

    async def run() -> None:
        current_task = asyncio.current_task()
        expected_error = ValueError if failure_source == 'producer' else LookupError
        with pytest.raises(expected_error):
            await pipeline.run_benchmark_pipeline(producer(), asyncio.Queue(), _make_args(), None)
        assert peer_cancelled.is_set()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    monkeypatch.setattr(pipeline, 'statistic_benchmark_metric', consumer)
    asyncio.run(run())


@pytest.mark.parametrize('strategy_class', [ClosedLoopStrategy, OpenLoopStrategy])
def test_strategy_failure_cancels_in_flight_requests(strategy_class: type) -> None:
    blocked_request_cancelled = asyncio.Event()

    class FakeClient:

        async def post(self, request: Dict[str, int]) -> SimpleNamespace:
            if request['id'] == 1:
                await asyncio.sleep(0)
                raise RuntimeError('request failed')
            try:
                await asyncio.Event().wait()
            finally:
                blocked_request_cancelled.set()
            return SimpleNamespace(is_warmup=False)

    async def request_generator() -> AsyncIterator[Tuple[dict, bool]]:
        yield {'id': 1}, False
        yield {'id': 2}, False

    async def run() -> None:
        strategy = strategy_class(_make_args(), None, FakeClient(), asyncio.Queue(), request_generator())
        with pytest.raises(RuntimeError, match='request failed'):
            await strategy.run()
        assert blocked_request_cancelled.is_set()
        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    asyncio.run(run())


def test_multi_turn_strategy_failure_cancels_workers() -> None:
    blocked_worker_cancelled = asyncio.Event()

    async def run() -> None:
        strategy = MultiTurnStrategy(_make_args(), None, None, asyncio.Queue(), [[]])

        async def worker(worker_id: int) -> None:
            if worker_id == 0:
                await asyncio.sleep(0)
                raise RuntimeError('worker failed')
            try:
                await asyncio.Event().wait()
            finally:
                blocked_worker_cancelled.set()

        strategy._worker = worker
        with pytest.raises(RuntimeError, match='worker failed'):
            await strategy._run_phase(budget=2, is_warmup=False)
        assert blocked_worker_cancelled.is_set()
        current_task = asyncio.current_task()
        assert all(task is current_task or task.done() for task in asyncio.all_tasks())

    asyncio.run(run())


def test_exception_handler_preserves_original_exception() -> None:

    @exception_handler
    def fail() -> None:
        raise KeyError('original')

    with pytest.raises(KeyError, match='original'):
        fail()

    @exception_handler
    async def async_fail() -> None:
        raise LookupError('async original')

    with pytest.raises(LookupError, match='async original'):
        asyncio.run(async_fail())

    @exception_handler
    async def async_generator_fail() -> AsyncIterator[None]:
        if False:
            yield
        raise RuntimeError('generator original')

    async def consume_generator() -> None:
        async for _ in async_generator_fail():
            pass

    with pytest.raises(RuntimeError, match='generator original'):
        asyncio.run(consume_generator())


def test_existing_result_database_raises_file_exists_error(tmp_path) -> None:
    db_path = tmp_path / 'benchmark_data.db'
    db_path.touch()

    with pytest.raises(FileExistsError, match=str(db_path)):
        get_result_db_path(SimpleNamespace(outputs_dir=str(tmp_path)))


class TestSignalHandlerGracefulShutdown:
    """SIGINT/SIGTERM must cancel pending tasks instead of stopping the loop.

    ``loop.stop()`` used to make ``run_until_complete`` raise a confusing
    ``RuntimeError: Event loop stopped before Future completed`` while skipping
    every ``finally`` block of the benchmark coroutine.
    """

    def test_running_coroutine_is_cancelled_and_cleanup_runs(self) -> None:
        loop = asyncio.new_event_loop()
        cleanup: List[str] = []

        async def benchmark_coroutine() -> None:
            # Simulate the loop firing the registered SIGINT callback mid-run.
            loop.call_soon(signal_handler, 'SIGINT', loop)
            try:
                await asyncio.sleep(30)
            finally:
                cleanup.append('ran')

        try:
            with pytest.raises(asyncio.CancelledError):
                loop.run_until_complete(benchmark_coroutine())
            assert cleanup == ['ran']
        finally:
            loop.close()

    def test_in_flight_requests_are_cancelled_too(self) -> None:
        loop = asyncio.new_event_loop()
        in_flight_cleanup: List[str] = []

        async def in_flight_request() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                in_flight_cleanup.append('ran')

        async def benchmark_coroutine() -> None:
            _task = asyncio.create_task(in_flight_request())
            await asyncio.sleep(0)  # let the in-flight request start
            loop.call_soon(signal_handler, 'SIGTERM', loop)
            await asyncio.sleep(30)

        try:
            with pytest.raises(asyncio.CancelledError):
                loop.run_until_complete(benchmark_coroutine())
            # Drain the cancellation delivered to the in-flight request.
            loop.run_until_complete(asyncio.sleep(0))
            assert in_flight_cleanup == ['ran']
        finally:
            loop.close()

    def test_sigint_exits_cleanly_after_cleanup(self, tmp_path: Path) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import os
            import signal
            import sys

            sys.path.insert(0, sys.argv[2])

            from evalscope.perf.arguments import Arguments, add_argument
            import evalscope.perf.main as perf_main

            args = Arguments(model='test-model', api='openai', number=1, parallel=1, rate=-1)
            args.number = 1
            args.parallel = 1
            args.rate = -1

            async def interrupted(_: Arguments) -> None:
                loop = asyncio.get_running_loop()
                loop.call_later(0.05, os.kill, os.getpid(), signal.SIGINT)
                try:
                    await asyncio.Event().wait()
                finally:
                    print('CLEANUP_RAN=True', flush=True)

            output_path = sys.argv[1]

            def run_test_perf(cli_args: object) -> None:
                perf_main.run_one_benchmark(args, output_path)

            perf_main.run_benchmark = interrupted
            perf_main.run_perf_benchmark = run_test_perf

            from evalscope.cli.cli import run_cmd

            sys.argv = ['evalscope', 'perf', '--model', 'test-model']
            run_cmd()
            """
        )

        result = subprocess.run(
            [sys.executable, '-c', script, str(tmp_path), str(Path(__file__).parents[2])],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        assert result.returncode == 130
        assert 'CLEANUP_RAN=True' in result.stdout
        assert 'Traceback' not in result.stderr
        assert 'CancelledError' not in result.stderr

    def test_internal_cancellation_is_not_treated_as_a_signal(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        async def cancelled_benchmark(_args: Arguments) -> None:
            raise asyncio.CancelledError

        monkeypatch.setattr(perf_main, 'run_benchmark', cancelled_benchmark)

        with pytest.raises(asyncio.CancelledError):
            perf_main.run_one_benchmark(_make_args(), str(tmp_path))


def test_aiohttp_client_context_returns_self_and_closes() -> None:
    async def run() -> None:
        client = AioHttpClient(_make_args(), None)
        async with client as entered:
            assert entered is client
            assert not client.client.closed
        assert client.client.closed
        await client.__aexit__(None, None, None)

    asyncio.run(run())


class LocalOpenAIServer:

    def __init__(self) -> None:
        self.request_count = 0
        self.runner: Any = None

    async def handle(self, request: web.Request) -> web.Response:
        await request.json()
        self.request_count += 1
        return web.json_response({
            'id': 'chatcmpl-local',
            'object': 'chat.completion',
            'choices': [{
                'index': 0,
                'message': {
                    'role': 'assistant',
                    'content': 'ok'
                },
                'finish_reason': 'stop',
            }],
            'usage': {
                'prompt_tokens': 1,
                'completion_tokens': 1,
                'total_tokens': 2
            },
        })

    def add_routes(self, app: web.Application) -> None:
        app.router.add_post('/v1/chat/completions', self.handle)

    async def start(self) -> int:
        app = web.Application()
        self.add_routes(app)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await site.start()
        return site._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        await self.runner.cleanup()


def test_local_benchmarks_run_sequentially_and_concurrently(tmp_path) -> None:
    def make_args(port: int, name: str) -> Arguments:
        output_dir = tmp_path / name
        output_dir.mkdir()
        args = _make_args(
            url=f'http://127.0.0.1:{port}/v1/chat/completions',
            prompt='hello',
            stream=False,
            no_test_connection=True,
            outputs_dir=str(output_dir),
        )
        args.outputs_dir = str(output_dir)
        return args

    async def run() -> int:
        server = LocalOpenAIServer()
        port = await server.start()
        try:
            await run_benchmark(make_args(port, 'sequential-one'))
            await run_benchmark(make_args(port, 'sequential-two'))
            await asyncio.gather(
                run_benchmark(make_args(port, 'concurrent-one')),
                run_benchmark(make_args(port, 'concurrent-two')),
            )
            return server.request_count
        finally:
            await server.close()

    assert asyncio.run(run()) == 8


class LocalExporterServer(LocalOpenAIServer):

    def __init__(self, enabled: bool, failure: str) -> None:
        super().__init__()
        self.enabled = enabled
        self.failure = failure
        self.request_started = asyncio.Event()
        self.release_request = asyncio.Event()
        self.third_scrape_started = asyncio.Event()
        self.release_scrape = asyncio.Event()
        self.scrape_count = 0

    def add_routes(self, app: web.Application) -> None:
        super().add_routes(app)
        app.router.add_get('/metrics', self.handle_metrics)

    async def handle(self, request: web.Request) -> web.Response:
        self.request_started.set()
        if self.enabled:
            await self.release_request.wait()
        return await super().handle(request)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        assert request.query['token'] == 'test-exporter-secret'
        self.scrape_count += 1
        if self.scrape_count == 1:
            await self.request_started.wait()
            if self.failure == 'content-length':
                return web.Response(text='x' * 513)
            if self.failure == 'chunked':
                response = web.StreamResponse(headers={'Content-Type': 'text/plain'})
                await response.prepare(request)
                await response.write(b'x' * 256)
                await response.write(b'x' * 257)
                return response
            if self.failure == 'overflow':
                return web.Response(text=f'# TYPE gpu_utilization gauge\ngpu_utilization {"9" * 400}\n')
            raise web.HTTPServiceUnavailable()
        if self.scrape_count == 2:
            return web.Response(
                text=(
                    '# TYPE gpu_utilization gauge\n'
                    'gpu_utilization{device="0"} 42 1700000000123\n'
                    'gpu_utilization{device="1"} 84\n'
                    '# TYPE processed_requests counter\n'
                    'processed_requests 2\n'
                    'unselected_metric 1\n'
                )
            )
        self.third_scrape_started.set()
        await self.release_scrape.wait()
        return web.Response(text='')


async def _run_exporter_benchmark(
    tmp_path: Path, *, enabled: bool = True, cancel: bool = False, failure: str = 'http'
) -> Arguments:
    server = LocalExporterServer(enabled, failure)
    port = await server.start()
    try:
        parser = argparse.ArgumentParser()
        add_argument(parser)
        argv = [
            '--model', 'test-model', '--url', f'http://127.0.0.1:{port}/v1/chat/completions',
            '--prompt', 'hello', '--number', '1', '--warmup-num', '0', '--no-test-connection', '--no-stream',
            '--outputs-dir', str(tmp_path),
        ]
        if enabled:
            config = tmp_path / 'monitor.json'
            config.write_text(json.dumps({
                'endpoint': f'http://127.0.0.1:{port}/metrics?token=test-exporter-secret',
                'interval_seconds': 0.01,
                'timeout_seconds': 60,
                'metrics': ['gpu_utilization', 'processed_requests'],
            }), encoding='utf-8')
            argv.extend(['--monitor', f'@{config}'])
        args = Arguments.from_args(parser.parse_args(argv))
        # The run dispatcher assigns the current sweep values before calling the benchmark.
        args.number = args.number[0]
        args.parallel = args.parallel[0]
        args.rate = args.rate[0]
        async with asyncio.timeout(5):
            if not enabled:
                await run_benchmark(args)
                assert server.scrape_count == 0
                return args

            task = asyncio.create_task(run_benchmark(args))
            third_scrape = asyncio.create_task(server.third_scrape_started.wait())
            try:
                # Starting a third scrape guarantees the first two have been written.
                done, _ = await asyncio.wait((task, third_scrape), return_when=asyncio.FIRST_COMPLETED)
                if task in done:
                    await task
                    pytest.fail('Benchmark finished before the third scrape.')
                if cancel:
                    with pytest.raises(asyncio.CancelledError):
                        task.cancel()
                        await task
                else:
                    server.release_request.set()
                    await task
            finally:
                task.cancel()
                third_scrape.cancel()
                await asyncio.gather(task, third_scrape, return_exceptions=True)
        return args
    finally:
        server.release_request.set()
        server.release_scrape.set()
        await server.close()


@pytest.mark.parametrize(
    ('failure', 'error'), [('http', 'HTTP 503'), ('content-length', 'Response exceeds 512 bytes'),
                           ('chunked', 'Response exceeds 512 bytes'), ('overflow', 'OverflowError')]
)
def test_exporter_samples_align_with_native_perf_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, error: str
) -> None:
    benchmark_thread = threading.get_ident()
    parse = monitor._parse_samples
    write = monitor._write_line

    def parse_off_loop(body: str, names: set[str]) -> list[dict[str, object]]:
        assert threading.get_ident() != benchmark_thread
        return parse(body, names)

    def write_off_loop(path: Path, mode: str, record: dict[str, object]) -> None:
        assert threading.get_ident() != benchmark_thread
        write(path, mode, record)

    monkeypatch.setattr(monitor, '_MAX_SCRAPE_BYTES', 512)
    monkeypatch.setattr(monitor, '_parse_samples', parse_off_loop)
    monkeypatch.setattr(monitor, '_write_line', write_off_loop)
    args = asyncio.run(_run_exporter_benchmark(tmp_path, failure=failure))
    artifact = tmp_path / 'monitor.jsonl'
    header, gap, scrape = map(json.loads, artifact.read_text(encoding='utf-8').splitlines())
    assert header['schema_version'] == 1
    assert args.monitor is not None
    assert args.monitor.endpoint.query == 'token=test-exporter-secret'
    endpoint = str(args.monitor.endpoint).split('?')[0]
    assert header['endpoint'] == endpoint
    assert json.loads((tmp_path / 'benchmark_args.json').read_text(encoding='utf-8'))['monitor']['endpoint'] == endpoint
    assert json.loads(str(args))['monitor']['endpoint'] == endpoint
    assert gap['status'] == 'error'
    assert gap['error'] == error
    assert gap['samples'] == []
    assert scrape['status'] == 'ok'
    assert scrape['samples'] == [
        {
            'family': 'gpu_utilization', 'type': 'gauge', 'name': 'gpu_utilization',
            'labels': {'device': '0'}, 'value': 42, 'exporter_unix_seconds': 1700000000.123,
        },
        {
            'family': 'gpu_utilization', 'type': 'gauge', 'name': 'gpu_utilization',
            'labels': {'device': '1'}, 'value': 84, 'exporter_unix_seconds': None,
        },
        {
            'family': 'processed_requests', 'type': 'counter', 'name': 'processed_requests',
            'labels': {}, 'value': 2, 'exporter_unix_seconds': None,
        },
    ]

    with sqlite3.connect(tmp_path / 'benchmark_data.db') as connection:
        start, end = connection.execute(
            'SELECT start_time, completed_time FROM result WHERE success = 1'
        ).fetchone()
    scrape_time = header['anchor_monotonic_seconds'] + (scrape['unix_seconds'] - header['anchor_unix_seconds'])
    assert start < scrape_time < end
    assert scrape_time == pytest.approx(scrape['monotonic_seconds'], rel=0, abs=1e-6)
    timeline = json.loads((tmp_path / 'workload_timeline.json').read_text(encoding='utf-8'))
    assert 0 < scrape_time - timeline['wall_start'] < timeline['points'][0]['t']


def test_disabled_monitor_creates_no_artifact(tmp_path: Path) -> None:
    asyncio.run(_run_exporter_benchmark(tmp_path, enabled=False))
    assert not (tmp_path / 'monitor.jsonl').exists()


@pytest.mark.parametrize('stop_during', ['header', 'first-response'])
def test_short_benchmark_records_initial_scrape_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_during: str
) -> None:
    writing = monitor._write_off_loop

    async def run() -> None:
        ready = asyncio.Event()
        finish = asyncio.Event()
        server = LocalExporterServer(enabled=False, failure='http')

        async def blocked_metrics(request: web.Request) -> web.Response:
            ready.set()
            await finish.wait()
            return web.Response(text='')

        async def blocked_header(write: Any, *args: object) -> None:
            await writing(write, *args)
            if write is monitor._write_line:
                ready.set()
                await finish.wait()

        async def consumer(
            queue: asyncio.Queue, args: Arguments, api_plugin: Any, completed_event: asyncio.Event
        ) -> Tuple[None, None, None, str]:
            await completed_event.wait()
            return None, None, None, ''

        async def produce() -> None:
            await ready.wait()

        monkeypatch.setattr(pipeline, 'statistic_benchmark_metric', consumer)
        monkeypatch.setattr(server, 'handle_metrics', blocked_metrics)
        if stop_during == 'header':
            monkeypatch.setattr(monitor, '_write_off_loop', blocked_header)
        port = await server.start()
        try:
            args = _make_args(
                outputs_dir=str(tmp_path),
                monitor={'endpoint': f'http://127.0.0.1:{port}/metrics', 'timeout_seconds': 60},
            )
            async with asyncio.timeout(5):
                await pipeline.run_benchmark_pipeline(produce(), asyncio.Queue(), args, None)
        finally:
            finish.set()
            await server.close()

    asyncio.run(run())
    header, gap = map(json.loads, (tmp_path / 'monitor.jsonl').read_text(encoding='utf-8').splitlines())
    assert gap['status'] == 'error'
    assert gap['samples'] == []
    assert gap['monotonic_seconds'] >= header['anchor_monotonic_seconds']


def test_monitor_cancellation_preserves_completed_scrapes(tmp_path: Path) -> None:
    asyncio.run(_run_exporter_benchmark(tmp_path, cancel=True))
    lines = (tmp_path / 'monitor.jsonl').read_text(encoding='utf-8').splitlines()
    assert [json.loads(line)['status'] for line in lines[1:]] == ['error', 'ok']
