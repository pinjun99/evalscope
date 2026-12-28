import asyncio
import json
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from aiohttp import ClientError, ClientResponse, ClientResponseError, ClientSession, ClientTimeout

from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.perf.arguments import MonitorConfig

logger = get_logger()

_COUNTER_TYPE = re.compile(
    r'^([ \t]*#[ \t]*TYPE[ \t]+([a-zA-Z_:][a-zA-Z0-9_:]*)[ \t]+)counter[ \t]*\r?$',
    re.MULTILINE,
)
_PROMETHEUS_TEXT = 'text/plain; version=0.0.4; charset=utf-8'
_MAX_SCRAPE_BYTES = 1024 * 1024


def _parse_samples(body: str, names: set[str]) -> list[dict[str, object]]:
    from prometheus_client.parser import text_string_to_metric_families

    # Counters group samples like gauges in text 0.0.4. Parsing them as gauges
    # keeps the family and sample names from being normalized to OpenMetrics.
    counter_names = {match[2] for match in _COUNTER_TYPE.finditer(body)}
    body = _COUNTER_TYPE.sub(r'\1gauge', body)

    samples: list[dict[str, object]] = []
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            if names and family.name not in names and sample.name not in names:
                continue
            timestamp = None if sample.timestamp is None else float(sample.timestamp)
            if timestamp is not None and not math.isfinite(timestamp):
                raise ValueError('Invalid exporter timestamp.')
            samples.append(
                {
                    'family': family.name,
                    'type': 'counter' if family.name in counter_names else family.type,
                    'name': sample.name,
                    'labels': sample.labels,
                    'value': sample.value if math.isfinite(sample.value) else str(sample.value),
                    'exporter_unix_seconds': timestamp,
                }
            )
    return samples


class _ScrapeTooLarge(ValueError):
    pass


async def _read_body(response: ClientResponse) -> bytearray:
    if response.content_length is not None and response.content_length > _MAX_SCRAPE_BYTES:
        raise _ScrapeTooLarge
    body = bytearray()
    async for chunk in response.content.iter_chunked(64 * 1024):
        if len(body) + len(chunk) > _MAX_SCRAPE_BYTES:
            raise _ScrapeTooLarge
        body.extend(chunk)
    return body


def _write_line(path: Path, mode: str, record: dict[str, object]) -> None:
    with path.open(mode, encoding='utf-8') as output:
        output.write(json.dumps(record, allow_nan=False) + '\n')


def _write_scrape(
    path: Path,
    body: bytearray | None,
    names: set[str],
    error: str | None,
    monotonic_seconds: float,
    unix_seconds: float,
) -> None:
    samples: list[dict[str, object]] = []
    if body is not None:
        try:
            samples = _parse_samples(body.decode('utf-8'), names)
        except (ValueError, IndexError, OverflowError) as exc:
            error = type(exc).__name__
    _write_line(
        path,
        'a',
        {
            'status': 'ok' if error is None else 'error',
            'error': error,
            'monotonic_seconds': monotonic_seconds,
            'unix_seconds': unix_seconds,
            'samples': samples,
        },
    )


async def _write_off_loop(write: Callable[..., None], *args: object) -> None:
    pending = asyncio.get_running_loop().run_in_executor(None, write, *args)
    try:
        await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Finish the current line before the benchmark returns its artifacts.
        await pending
        raise


async def collect_exporter_metrics(config: 'MonitorConfig', outputs_dir: str) -> None:
    """Collect Prometheus text samples into a per-run JSON Lines artifact."""
    path = Path(outputs_dir) / 'monitor.jsonl'
    endpoint = str(config.endpoint)
    names = set(config.metrics)
    before = time.perf_counter()
    anchor_unix = time.time()
    anchor_monotonic = (before + time.perf_counter()) / 2
    first_scrape_recorded = False

    try:
        await _write_off_loop(
            _write_line,
            path,
            'x',
            {
                'schema_version': 1,
                'endpoint': config.endpoint_identity,
                'anchor_unix_seconds': anchor_unix,
                'anchor_monotonic_seconds': anchor_monotonic,
            },
        )
        async with ClientSession(
            timeout=ClientTimeout(total=config.timeout_seconds, ceil_threshold=math.inf),
            headers={'Accept': _PROMETHEUS_TEXT, 'Accept-Encoding': 'identity'},
            auto_decompress=False,
        ) as session:
            while True:
                started = time.perf_counter()
                error = None
                body = None
                try:
                    async with session.get(endpoint, allow_redirects=False) as response:
                        response.raise_for_status()
                        if response.status != 200 or response.content_type != 'text/plain':
                            raise ValueError('Expected a Prometheus text response with HTTP 200.')
                        if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                            raise ValueError('Expected an uncompressed Prometheus text response.')
                        body = await _read_body(response)
                except _ScrapeTooLarge:
                    error = f'Response exceeds {_MAX_SCRAPE_BYTES} bytes'
                except (ClientError, TimeoutError, ValueError) as exc:
                    error = f'HTTP {exc.status}' if isinstance(exc, ClientResponseError) else type(exc).__name__
                observed = time.perf_counter()
                # Once submitted, the write finishes even if the task is cancelled.
                first_scrape_recorded = True
                await _write_off_loop(
                    _write_scrape, path, body, names, error, observed, anchor_unix + (observed - anchor_monotonic)
                )
                await asyncio.sleep(max(0, config.interval_seconds - (time.perf_counter() - started)))
    except asyncio.CancelledError:
        if not first_scrape_recorded:
            observed = time.perf_counter()
            await _write_off_loop(
                _write_scrape,
                path,
                None,
                names,
                'Collection stopped before the first scrape completed',
                observed,
                anchor_unix + (observed - anchor_monotonic),
            )
        raise
    except (ImportError, OSError) as exc:
        logger.warning(f'Exporter monitoring stopped for {path}: {exc}')
