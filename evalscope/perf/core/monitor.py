import asyncio
import json
import math
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import ClientError, ClientResponseError, ClientSession, ClientTimeout

from evalscope.utils.logger import get_logger

if TYPE_CHECKING:
    from evalscope.perf.arguments import MonitorConfig

logger = get_logger()

_COUNTER_TYPE = re.compile(
    r'^([ \t]*#[ \t]*TYPE[ \t]+([a-zA-Z_:][a-zA-Z0-9_:]*)[ \t]+)counter[ \t]*\r?$',
    re.MULTILINE,
)
_PROMETHEUS_TEXT = 'text/plain; version=0.0.4; charset=utf-8'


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


async def collect_exporter_metrics(config: 'MonitorConfig', outputs_dir: str) -> None:
    """Collect Prometheus text samples into a per-run JSON Lines artifact."""
    path = Path(outputs_dir) / 'monitor.jsonl'
    endpoint = str(config.endpoint)
    names = set(config.metrics)
    before = time.perf_counter()
    anchor_unix = time.time()
    anchor_monotonic = (before + time.perf_counter()) / 2

    try:
        with path.open('x', encoding='utf-8', buffering=1) as output:
            output.write(
                json.dumps(
                    {
                        'schema_version': 1,
                        'endpoint': endpoint,
                        'anchor_unix_seconds': anchor_unix,
                        'anchor_monotonic_seconds': anchor_monotonic,
                    }
                )
                + '\n'
            )
            async with ClientSession(
                timeout=ClientTimeout(total=config.timeout_seconds, ceil_threshold=math.inf),
                headers={'Accept': _PROMETHEUS_TEXT},
            ) as session:
                while True:
                    started = time.perf_counter()
                    status = 'ok'
                    error = None
                    samples: list[dict[str, object]] = []
                    try:
                        async with session.get(endpoint, allow_redirects=False) as response:
                            response.raise_for_status()
                            if response.status != 200 or response.content_type != 'text/plain':
                                raise ValueError('Expected a Prometheus text response with HTTP 200.')
                            body = await response.text(encoding='utf-8')
                        observed = time.perf_counter()
                        samples = _parse_samples(body, names)
                    except (ClientError, TimeoutError, ValueError, IndexError) as exc:
                        observed = time.perf_counter()
                        status = 'error'
                        error = f'HTTP {exc.status}' if isinstance(exc, ClientResponseError) else type(exc).__name__

                    output.write(
                        json.dumps(
                            {
                                'status': status,
                                'error': error,
                                'monotonic_seconds': observed,
                                'unix_seconds': anchor_unix + (observed - anchor_monotonic),
                                'samples': samples,
                            },
                            allow_nan=False,
                        )
                        + '\n'
                    )
                    await asyncio.sleep(max(0, config.interval_seconds - (time.perf_counter() - started)))
    except (ImportError, OSError) as exc:
        logger.warning(f'Exporter monitoring stopped for {path}: {exc}')
