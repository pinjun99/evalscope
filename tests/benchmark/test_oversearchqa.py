"""Tests for the OverSearchQA adapter: local loading, IDs, and release counts."""

import json
from pathlib import Path

import pytest

from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig

RELEASE_COUNTS = {'AU': 292, 'FP': 384, 'UC': 512}
RELEASE_DATA = Path(__file__).parent / 'fixtures' / 'oversearchqa'


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')


def _record(
    record_id: str,
    question: str,
    *,
    category: str,
    should_abstain: bool,
    answer: str | list[str] | None = 'gold',
) -> dict:
    return {
        'id': record_id,
        'data_source': 'fixture',
        'question': question,
        'answer': answer,
        'should_abstain': should_abstain,
        'category': category,
    }


def _adapter(local_path: Path, subset_list: list[str] | None = None):
    dataset_args: dict = {'local_path': str(local_path)}
    if subset_list is not None:
        dataset_args['subset_list'] = subset_list
    return get_benchmark(
        'oversearchqa',
        TaskConfig(datasets=['oversearchqa'], dataset_args={'oversearchqa': dataset_args}),
    )


def test_oversearchqa_is_registered() -> None:
    adapter = get_benchmark('oversearchqa')
    assert adapter.benchmark_meta.name == 'oversearchqa'
    assert adapter.benchmark_meta.subset_list == ['AU', 'FP', 'UC']
    assert adapter.benchmark_meta.metric_list == ['answer_accuracy', 'abstention_accuracy', 'accuracy']


def test_load_preserves_ids_and_sends_only_the_question(tmp_path: Path) -> None:
    shared_question = 'How does design diversity impact future advancements?'
    _write_jsonl(
        tmp_path / 'AU.json',
        [
            _record('4c0666d6e461', shared_question, category='AU', should_abstain=True, answer=None),
            _record('73a689917598', shared_question, category='AU', should_abstain=True, answer='unknown'),
            _record(
                '5a389d44d79c',
                'who is playing halftime show super bowl 50?',
                category='AU',
                should_abstain=False,
                answer=['Beyoncé', 'Coldplay'],
            ),
        ],
    )
    _write_jsonl(
        tmp_path / 'FP.json',
        [_record('f0023330c66e', 'who did we buy texas from?', category='FP', should_abstain=True)],
    )
    _write_jsonl(
        tmp_path / 'UC.json',
        [_record('26f2308c0dc3', 'Does Cthia migrate?\nContext: taxon notes', category='UC', should_abstain=True)],
    )

    adapter = _adapter(tmp_path)
    test_dataset, fewshot = adapter.load()

    assert fewshot is None
    assert list(test_dataset.keys()) == ['AU', 'FP', 'UC']
    au_samples = list(test_dataset['AU'])
    assert [sample.metadata['id'] for sample in au_samples] == [
        '4c0666d6e461',
        '73a689917598',
        '5a389d44d79c',
    ]
    assert [sample.input for sample in au_samples[:2]] == [shared_question, shared_question]
    assert au_samples[2].target == ['Beyoncé', 'Coldplay']
    assert au_samples[0].metadata['should_abstain'] is True
    assert au_samples[2].metadata['should_abstain'] is False
    assert list(test_dataset['UC'])[0].input == 'Does Cthia migrate?\nContext: taxon notes'
    for subset in test_dataset.values():
        for sample in subset:
            assert sample.input == sample.metadata['question']
            assert 'should_abstain' not in str(sample.input)
            assert sample.metadata['id'] not in str(sample.input)


def test_load_reads_release_files_from_a_data_subdirectory(tmp_path: Path) -> None:
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _write_jsonl(data_dir / 'AU.json', [_record('au-1', 'AU question', category='AU', should_abstain=True)])
    _write_jsonl(data_dir / 'FP.json', [_record('fp-1', 'FP question', category='FP', should_abstain=False)])
    _write_jsonl(data_dir / 'UC.json', [_record('uc-1', 'UC question', category='UC', should_abstain=True)])

    test_dataset, _ = _adapter(tmp_path).load()
    assert [sample.metadata['id'] for sample in test_dataset['FP']] == ['fp-1']


def test_missing_local_directory_raises(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path / 'missing')
    with pytest.raises(FileNotFoundError, match='local_path'):
        adapter.load()


def test_release_counts_match_table_9() -> None:
    adapter = _adapter(RELEASE_DATA)
    test_dataset, _ = adapter.load()

    ids: list[str] = []
    questions: list[str] = []
    answerable = 0
    unanswerable = 0
    for subset, expected in RELEASE_COUNTS.items():
        samples = list(test_dataset[subset])
        assert len(samples) == expected
        ids.extend(sample.metadata['id'] for sample in samples)
        questions.extend(sample.input for sample in samples)
        answerable += sum(1 for sample in samples if not sample.metadata['should_abstain'])
        unanswerable += sum(1 for sample in samples if sample.metadata['should_abstain'])

    assert len(ids) == 1188
    assert len(set(ids)) == 1188
    assert len(set(questions)) == 1186
    assert answerable == 594
    assert unanswerable == 594
