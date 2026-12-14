"""Regression tests for single-pass Workgrade Record Changes scoring."""

import json
from typing import Any

import pytest

from evalscope.api.benchmark import DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

_BENCHMARK = 'workgrade_record_changes'
_KEY = {f'job-{index}': ['approved-record', 4, 'order'] for index in range(1, 16)}


def _score(adapter: DefaultDataAdapter, sample: Sample, reply: str) -> SampleScore:
    state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', reply), completed=True)
    return adapter.calculate_metrics(state)


def test_workgrade_record_changes() -> None:
    config = TaskConfig(model='mock', datasets=[_BENCHMARK], dataset_hub='huggingface')
    adapter = get_benchmark(_BENCHMARK, config)
    assert isinstance(adapter, DefaultDataAdapter)
    assert adapter.dataset_id == 'Cryptojim/workgrade-record-changes'
    assert adapter.dataset_revision == '350780ca784ee570de9dfac23ac74f133c89f823'
    assert adapter.subset_list == ['prompts']
    assert adapter.eval_split == 'test'
    assert adapter.primary_metric is not None
    assert adapter.primary_metric.name == 'order_accuracy'

    scores = []
    for index in range(5):
        condition = f'condition-{index}'
        prompt = f' Condition {index}\nReturn JSON with {{"job": ["record", 4, "order"]}}.\n'
        sample = adapter.record_to_sample({'condition': condition, 'prompt': prompt, 'expected_json': json.dumps(_KEY)})
        assert isinstance(sample, Sample)
        assert sample.input == prompt
        messages = adapter.process_sample_str_input(sample, 'prompts')
        assert messages == [ChatMessageUser(content=prompt)]
        sample.input = messages

        reply = _KEY if index < 4 else {**_KEY, 'job-1': ['approved-record', 3, 'order']}
        score = _score(adapter, sample, json.dumps(reply))
        assert score.score.metadata is not None
        assert score.score.metadata['condition'] == condition
        assert score.score.metadata['correct'] == (15 if index < 4 else 14)
        assert score.score.metadata['total'] == 15
        scores.append(score)

    assert [score.score.value for score in scores] == [{'order_accuracy': 1.0}] * 4 + [{'order_accuracy': 14 / 15}]
    (overall,) = adapter.aggregate_subset('prompts', scores)
    assert overall.metric_name == 'order_accuracy'
    assert overall.aggregation == 'mean'
    assert overall.num == 5
    assert overall.score == pytest.approx(74 / 75)
