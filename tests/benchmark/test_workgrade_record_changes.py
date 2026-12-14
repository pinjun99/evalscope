"""Regression tests for single-pass Workgrade Record Changes scoring."""

import gzip
import json
from pathlib import Path

import pytest

from evalscope.api.benchmark import DefaultDataAdapter
from evalscope.api.dataset import MemoryDataset, RemoteDataLoader, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import SampleScore
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.constants import HubType

_BENCHMARK = 'workgrade_record_changes'
_KEY = {f'job-{index}': ['approved-record', 4, 'order'] for index in range(1, 16)}


@pytest.fixture
def adapter() -> DefaultDataAdapter:
    config = TaskConfig(model='mock', eval_type='mock_llm', datasets=[_BENCHMARK], dataset_hub='huggingface')
    return get_benchmark(_BENCHMARK, config)


def _score(adapter: DefaultDataAdapter, sample: Sample, reply: str) -> SampleScore:
    state = TaskState(model='mock', sample=sample, output=ModelOutput.from_content('mock', reply), completed=True)
    return adapter.calculate_metrics(state)


def test_workgrade_record_changes(adapter: DefaultDataAdapter) -> None:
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
        (message,) = adapter.process_sample_str_input(sample, 'prompts')
        assert isinstance(message, ChatMessageUser)
        assert message.content == prompt
        sample.input = [message]
        sample.id = index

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


@pytest.mark.parametrize(
    ('reply', 'correct'),
    [
        pytest.param(json.dumps({**_KEY, 'job-1': ['superseded-record', 4, 'order']}), 14, id='wrong-record'),
        pytest.param(json.dumps({**_KEY, 'job-1': ['approved-record', 4, 'ask']}), 14, id='wrong-action'),
        pytest.param(json.dumps({key: row for key, row in _KEY.items() if key != 'job-1'}), 14, id='missing-job'),
        pytest.param(json.dumps(_KEY)[:-1], 0, id='malformed-json'),
        pytest.param(json.dumps(_KEY)[:-1] + ', "job-1": ["approved-record", 4, "order"]}', 0, id='duplicate-key'),
        pytest.param(json.dumps({**_KEY, 'unknown-job': _KEY['job-1']}), 0, id='unknown-job'),
    ],
)
def test_workgrade_exact_grading(adapter: DefaultDataAdapter, reply: str, correct: int) -> None:
    sample = adapter.record_to_sample(
        {'condition': 'history', 'prompt': 'Grade these work orders.', 'expected_json': json.dumps(_KEY)}
    )
    sample.input = adapter.process_sample_str_input(sample, 'prompts')
    score = _score(adapter, sample, reply).score
    assert score.value == {'order_accuracy': correct / 15}
    assert score.metadata['correct'] == correct
    assert score.metadata['total'] == 15
    assert score.metadata['by_job'] == {job: correct == 14 and job != 'job-1' for job in _KEY}


def test_workgrade_published_replay(adapter: DefaultDataAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    # Workgrade Benchmarks (workgrade.org), changing-instructions study, December 2026.
    # The fixture retains prompts, keys, raw replies, and passing job IDs from the signed snapshot.
    # https://github.com/WorkgradeAI/workgrade-benchmarks/tree/311e36aee327bb4b09cf4da14cd0347bf5135d0a/studies/record-changes
    fixture_path = Path(__file__).parent / 'fixtures' / 'workgrade_record_changes.json.gz'
    with gzip.open(fixture_path, 'rt', encoding='utf-8') as fixture:
        study = json.load(fixture)

    def load_published_prompts(loader: RemoteDataLoader) -> MemoryDataset:
        assert loader.data_source == HubType.HUGGINGFACE
        assert loader.data_id_or_path == 'Cryptojim/workgrade-record-changes'
        assert loader.version == '350780ca784ee570de9dfac23ac74f133c89f823'
        assert (loader.subset, loader.split) == ('prompts', 'test')
        return MemoryDataset([loader.sample_fields(record) for record in study['conditions'].values()])

    monkeypatch.setattr(RemoteDataLoader, 'load', load_published_prompts)
    adapter.dataset_hub = HubType.MODELSCOPE
    dataset = adapter.load_dataset()
    assert list(dataset.keys()) == ['prompts']
    assert adapter.dataset_hub == HubType.MODELSCOPE

    samples = {sample.metadata['condition']: sample for sample in dataset['prompts']}
    assert len(dataset['prompts']) == 5
    assert samples.keys() == study['conditions'].keys()
    for condition, sample in samples.items():
        (message,) = sample.input
        assert isinstance(message, ChatMessageUser)
        assert message.content == study['conditions'][condition]['prompt']
        assert sample.tools is None

    missing = correct = total = 0
    scores = []
    for index, call in enumerate(study['calls']):
        if call['answer'] is None:
            assert call['passed_jobs'] is None
            missing += 1
            continue
        condition = 'history' if call['variant'] in {'repeat2', 'repeat3'} else call['variant']
        sample = samples[condition].model_copy(update={'id': index})
        score = _score(adapter, sample, call['answer'])
        assert score.score.metadata['condition'] == condition
        expected = set(call['passed_jobs'])
        assert score.score.metadata['by_job'] == {job: job in expected for job in json.loads(sample.target)}, (
            call['model'], call['variant']
        )
        correct += score.score.metadata['correct']
        total += score.score.metadata['total']
        scores.append(score)

    assert (missing, correct, total) == (5, 2786, 3075)
    (overall,) = adapter.aggregate_subset('prompts', scores)
    assert overall.num == 205
    assert overall.score == pytest.approx(2786 / 3075)
