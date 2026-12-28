"""Render saved exporter scrapes alongside request measurements."""

from __future__ import annotations

import math
from collections import Counter
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, FiniteFloat, ValidationError

from .perf_charts import ChartBuilder

if TYPE_CHECKING:
    from evalscope.perf.utils.perf_models import RequestRecord


class _Header(BaseModel):
    schema_version: int
    endpoint: str
    anchor_monotonic_seconds: FiniteFloat


class _Sample(BaseModel):
    family: str
    type: str
    name: str
    labels: dict[str, str]
    value: FiniteFloat | str

    @property
    def is_cumulative(self) -> bool:
        return self.type == 'counter' or (
            self.type in ('histogram', 'summary')
            and self.name in (f'{self.family}_bucket', f'{self.family}_count', f'{self.family}_sum')
        )


class _Scrape(BaseModel):
    monotonic_seconds: FiniteFloat
    error: str | None
    samples: list[_Sample]


def _load_scrapes(path: Path) -> tuple[_Header, list[_Scrape]] | None:
    try:
        with path.open(encoding='utf-8') as file:
            header = _Header.model_validate_json(file.readline())
            if header.schema_version != 1:
                return None
            scrapes = []
            for line in file:
                try:
                    scrapes.append(_Scrape.model_validate_json(line))
                except ValidationError:
                    # A copied or interrupted artifact can end in a partial line.
                    continue
    except (OSError, UnicodeError, ValidationError):
        return None
    return header, scrapes


def _rate_series(times: list[float], values: list[float | None]) -> list[float | None]:
    rates: list[float | None] = [None]
    for before, after, start, end in zip(values, values[1:], times, times[1:]):
        rate = None
        if before is not None and after is not None and after >= before and end > start:
            rate = (after - before) / (end - start)
        rates.append(rate if rate is not None and math.isfinite(rate) else None)
    return rates


def build_monitor_chart(path: Path, requests: list[RequestRecord]) -> str:
    """Show exporter values, rates and gaps on the benchmark request clock."""
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    data = _load_scrapes(path)
    if data is None:
        return ''
    header, scrapes = data
    anchor = header.anchor_monotonic_seconds
    times = [scrape.monotonic_seconds - anchor for scrape in scrapes]
    series: dict[tuple[str, str, tuple[tuple[str, str], ...]], dict[int, _Sample]] = {}
    failures = []
    for index, scrape in enumerate(scrapes):
        if scrape.error is not None:
            failures.append((times[index], escape(scrape.error)))
            continue
        for sample in scrape.samples:
            key = (sample.type, sample.name, tuple(sorted(sample.labels.items())))
            series.setdefault(key, {})[index] = sample

    raw, rates = [], []
    for (kind, name, labels), observations in series.items():
        values: list[float | None] = [None] * len(times)
        for index, sample in observations.items():
            if isinstance(sample.value, float):
                values[index] = sample.value
        cumulative = next(iter(observations.values())).is_cumulative
        label_text = ', '.join(f'{key}={value}' for key, value in labels)
        label = f'{name} {{{label_text}}}' if labels else name
        trace = go.Scatter(
            name=escape(f'{label} ({kind})'),
            x=times,
            y=_rate_series(times, values) if cumulative else values,
            mode='lines+markers',
            connectgaps=False,
        )
        (rates if cumulative else raw).append(trace)

    completed = [
        (request.completed_time - anchor, request.latency * 1000)
        for request in requests
        if request.success and request.completed_time > 0 and math.isfinite(request.completed_time)
    ]
    panels = []
    if completed:
        request_times, latencies = zip(*completed)
        counts = Counter(math.floor(t) for t in request_times)
        panels.extend(
            [
                ('Latency (ms)', [go.Scatter(x=request_times, y=latencies, mode='markers', showlegend=False)]),
                (
                    'Successful req/s',
                    [go.Bar(x=[t + 0.5 for t in counts], y=list(counts.values()), width=1, showlegend=False)],
                ),
            ]
        )
    if raw:
        panels.append(('Exporter value', raw))
    if rates:
        panels.append(('Exporter rate (/s)', rates))
    if failures:
        gap_times, errors = zip(*failures)
        panels.append(
            (
                'Scrape failures',
                [
                    go.Scatter(
                        x=gap_times,
                        y=[1] * len(gap_times),
                        text=errors,
                        mode='markers',
                        hovertemplate='%{text}<extra></extra>',
                        showlegend=False,
                    ),
                ],
            )
        )
    if not panels:
        return ''

    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True)
    for row, (title, traces) in enumerate(panels, start=1):
        fig.add_traces(traces, rows=[row] * len(traces), cols=[1] * len(traces))
        fig.update_yaxes(title_text=title, row=row, col=1, showticklabels=title != 'Scrape failures')
    fig.update_layout(
        **ChartBuilder.layout(
            title=escape(header.endpoint),
            height=150 + 135 * len(panels),
            legend=dict(orientation='v', x=1.02),
        )
    )
    fig.update_xaxes(title_text='Seconds since collection started', row=len(panels), col=1)
    return ChartBuilder.to_div(fig)
