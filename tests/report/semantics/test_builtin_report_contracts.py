from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

import evalscope  # noqa: F401  # imported for benchmark registration side effects
from evalscope import TaskConfig
from evalscope.api.benchmark.adapters import text2image_adapter
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Metric, MetricIdentity, MetricKind, SampleScore, Score
from evalscope.api.registry import get_benchmark
from evalscope.constants import ScoreStatus
from evalscope.report import Report
from evalscope.report.generator import ReportGenerator


def _sample_score(value: Dict[str, Any], sample_id: int = 0, category: str = '') -> SampleScore:
    return SampleScore(
        score=Score(value=value),
        sample_id=sample_id,
        sample_metadata={'category': category} if category else {},
    )


def _generate_report(benchmark_name: str, sample_scores: List[SampleScore]) -> Report:
    adapter = get_benchmark(benchmark_name)
    scores = adapter.aggregate_scores(sample_scores)
    return ReportGenerator.generate_report({'default': scores}, 'model', adapter)


@pytest.mark.parametrize(
    ('benchmark_name', 'sample_scores', 'primary_name', 'expected_semantics'),
    [
        (
            'k2_verifier',
            [_sample_score({
                'finish_reason_tool_call': 1,
                'successful_tool_call': 1,
                'should_call_tool': 1,
            })],
            'trigger_similarity',
            'quality.similarity.ratio',
        ),
        (
            'minimax_verifier',
            [_sample_score({
                'inference_error': 0,
                'error_only_reasoning': 0,
                'tool_calls_run': 1,
                'tool_calls_finish_tool_calls': 1,
                'tool_calls_schema_valid': 1,
                'expected_tool_call_labeled': 1,
                'tool_calls_match': 1,
                'language_following_checked': 1,
                'language_following_valid': 1,
                'repeat_ngram_checked': 1,
                'repeat_ngram_valid': 1,
                'scenario_check_checked': 1,
                'scenario_check_valid': 1,
            })],
            'tool_calls_match_rate',
            'quality.accuracy.ratio',
        ),
        (
            'mcp_atlas',
            [_sample_score({
                'coverage_score': 1.0,
                'pass': 1.0,
            })],
            'pass_rate',
            'quality.pass_at_k.ratio',
        ),
    ],
)
def test_vendor_benchmarks_generate_reports_from_actual_aggregators(
    benchmark_name: str,
    sample_scores: List[SampleScore],
    primary_name: str,
    expected_semantics: str,
) -> None:
    report = _generate_report(benchmark_name, sample_scores)

    assert report.primary_metric_identity is not None
    assert report.primary_metric_identity.name == primary_name
    assert report.primary_metric is not None
    assert report.primary_metric.semantics.semantic_id == expected_semantics
    assert report.primary_metric.semantics.kind is MetricKind.QUALITY


def test_minimax_auxiliary_rates_have_declared_directions() -> None:
    report = _generate_report(
        'minimax_verifier',
        [_sample_score({
            'inference_error': 0,
            'error_only_reasoning': 1,
            'tool_calls_run': 1,
            'tool_calls_finish_tool_calls': 1,
            'tool_calls_schema_valid': 1,
            'expected_tool_call_labeled': 1,
            'tool_calls_match': 1,
            'language_following_checked': 1,
            'language_following_valid': 1,
            'repeat_ngram_checked': 1,
            'repeat_ngram_valid': 1,
            'scenario_check_checked': 1,
            'scenario_check_valid': 1,
        })],
    )
    semantics = {metric.identity.name: metric.semantics for metric in report.metrics}

    assert semantics['error_only_reasoning_rate'].semantic_id == 'quality.error_rate.ratio'
    for name in ('language_following_success_rate', 'repeat_ngram_pass_rate', 'scenario_check_pass_rate'):
        assert semantics[name].semantic_id == 'quality.accuracy.ratio'
        assert semantics[name].kind is MetricKind.QUALITY


@pytest.mark.parametrize(
    ('benchmark_name', 'scorer_name', 'metric_result', 'primary_name'),
    [
        ('genai_bench', 'VQAScore', 0.73, 'vqa_model_score'),
        ('hpdv2', 'HPSv2.1Score', 0.73, 'hps_v2_1_score'),
        ('tifa160', 'PickScore', 0.73, 'pick_score'),
        ('evalmuse', 'FGA_BLIP2Score', {
            'overall_score': 0.73, 'object-detail': 0.61
        }, 'fga_blip2_score'),
        ('general_t2i', 'PickScore', 0.73, 'pick_score'),
    ],
)
def test_t2i_benchmarks_emit_structured_primary_and_breakdowns(
    benchmark_name: str,
    scorer_name: str,
    metric_result: Any,
    primary_name: str,
) -> None:
    adapter = get_benchmark(benchmark_name)
    sample_scores = []
    for sample_id, category in enumerate(('basic', 'advanced')):
        score = Score()
        adapter._record_metric_result(score, scorer_name, metric_result)
        sample_scores.append(SampleScore(score=score, sample_id=sample_id, sample_metadata={'category': category}))

    aggregates = adapter.aggregate_scores(sample_scores)
    identities = {aggregate.identity for aggregate in aggregates}
    report = ReportGenerator.generate_report({'default': aggregates}, 'model', adapter)

    primary_identity = MetricIdentity(name=primary_name, aggregation='mean', dimensions={'scope': 'overall'})
    assert primary_identity in identities
    assert MetricIdentity(name=primary_name, aggregation='mean', dimensions={'category': 'basic'}) in identities
    assert MetricIdentity(name=primary_name, aggregation='mean', dimensions={'category': 'advanced'}) in identities
    assert report.primary_metric_identity == primary_identity
    assert report.primary_metric is not None
    assert report.primary_metric.semantics.semantic_id == 'quality.model_score.unbounded'

    if isinstance(metric_result, dict):
        assert MetricIdentity(
            name=primary_name,
            aggregation='mean',
            dimensions={'component': 'object_detail'},
        ) in identities


def test_general_t2i_does_not_force_an_unknown_metric_to_primary() -> None:
    config = TaskConfig(
        datasets=['general_t2i'],
        dataset_args={'general_t2i': {
            'metric_list': ['VendorScore']
        }},
    )
    adapter = get_benchmark('general_t2i', config)
    score = Score()
    adapter._record_metric_result(score, 'VendorScore', 3.5)

    aggregates = adapter.aggregate_scores([SampleScore(score=score, sample_id=0)])
    report = ReportGenerator.generate_report({'default': aggregates}, 'model', adapter)

    assert adapter.primary_metric is None
    assert report.primary_metric_identity is None
    assert report.metrics[0].semantics.kind is MetricKind.DIAGNOSTIC


@pytest.mark.parametrize('with_second_metric', [False, True], ids=['psnr-only', 'two-metrics'])
def test_general_t2i_excludes_failed_psnr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_second_metric: bool
) -> None:
    metric_list = ['psnr']
    if with_second_metric:

        class ConstantMetric(Metric):
            def apply(self, predictions: List[str], references: List[str | List[str]]) -> List[float]:
                return [0.75] * len(predictions)

        get_metric = text2image_adapter.get_metric

        def get_test_metric(name: str) -> type[Metric]:
            return ConstantMetric if name == 'constant_metric' else get_metric(name)

        monkeypatch.setattr(text2image_adapter, 'get_metric', get_test_metric)
        metric_list.append('constant_metric')

    config = TaskConfig(
        model='test', datasets=['general_t2i'], dataset_args={'general_t2i': {'metric_list': metric_list}},
    )
    adapter = get_benchmark('general_t2i', config)
    for shade in (0, 100, 110, 255):
        Image.new('RGB', (2, 2), (shade, shade, shade)).save(tmp_path / f'{shade}.png')

    missing_reference = str(tmp_path / 'missing.png')
    rows = [
        {'prompt': 'gray', 'image_path': str(tmp_path / '100.png'), 'reference_image_path': str(tmp_path / '110.png')},
        {'prompt': 'no reference', 'image_path': str(tmp_path / '100.png')},
        {'prompt': 'missing file', 'image_path': str(tmp_path / '100.png'), 'reference_image_path': missing_reference},
        {'prompt': 'black', 'image_path': str(tmp_path / '0.png'), 'reference_image_path': str(tmp_path / '255.png')},
    ]
    reviews = []
    for sample_id, row in enumerate(rows):
        sample = adapter.record_to_sample(row)
        sample.id = sample_id
        reviews.append(adapter.calculate_metrics(TaskState(model='test', sample=sample, completed=True)))

    psnr_identity = MetricIdentity(name='psnr', aggregation='mean', dimensions={'scope': 'overall'})
    for cohort, expected_mean, expected_ids in [(reviews[:3], 28.1308, [0]), (reviews, 14.0654, [0, 3])]:
        aggregates = adapter.aggregate_subset('default', cohort)
        report = ReportGenerator.generate_report({'default': aggregates}, 'test', adapter)
        psnr = next(metric for metric in report.metrics if metric.identity == psnr_identity)
        assert (psnr.score, psnr.num) == (pytest.approx(expected_mean), len(expected_ids))
        assert next(aggregate for aggregate in aggregates if aggregate.identity == psnr_identity).ids == expected_ids
        if with_second_metric:
            second = next(metric for metric in report.metrics if metric.identity.name == 'constant_metric')
            assert (second.score, second.num) == (0.75, len(cohort))
            assert next(aggregate for aggregate in aggregates if aggregate.metric_name == 'constant_metric').ids == [
                review.sample_id for review in cohort
            ]

    failure_reasons = ('requires a reference image', f'No such file or directory: {missing_reference!r}')
    for review, reason in zip(reviews[1:3], failure_reasons):
        assert review.score.status is (ScoreStatus.DEGRADED if with_second_metric else ScoreStatus.EXCLUDED)
        assert review.score.value == ({'constant_metric': 0.75} if with_second_metric else {})
        assert reason in review.score.metadata['metric_errors']['psnr']

    assert reviews[3].score.status is ScoreStatus.SUCCESS
    assert reviews[3].score.value['psnr'] == 0.0


def test_general_t2i_excludes_all_components_when_one_conversion_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class ComponentMetric:
        def __call__(self, image_path: str, prompt: str) -> dict[str, float | str]:
            if prompt == 'invalid':
                return {'detail': 0.25, 'alignment': 'invalid'}
            return {'detail': 0.75, 'alignment': 0.5}

    monkeypatch.setattr(text2image_adapter, 'get_metric', lambda name: ComponentMetric)
    config = TaskConfig(
        model='test', datasets=['general_t2i'], dataset_args={'general_t2i': {'metric_list': ['component_metric']}},
    )
    adapter = get_benchmark('general_t2i', config)
    reviews = []
    for sample_id, prompt in enumerate(('valid', 'invalid')):
        sample = adapter.record_to_sample({'prompt': prompt, 'image_path': 'unused.png'})
        sample.id = sample_id
        reviews.append(adapter.calculate_metrics(TaskState(model='test', sample=sample, completed=True)))

    aggregates = adapter.aggregate_subset('default', reviews)
    report = ReportGenerator.generate_report({'default': aggregates}, 'test', adapter)

    assert {metric.identity.dimensions['component']: (metric.score, metric.num) for metric in report.metrics} == {
        'detail': (0.75, 1),
        'alignment': (0.5, 1),
    }
    assert reviews[1].score.status is ScoreStatus.EXCLUDED
    assert reviews[1].score.value == {}
    assert 'invalid' in reviews[1].score.metadata['metric_errors']['component_metric']


def test_general_t2i_records_reason_for_unsupported_pickscore_model(monkeypatch: pytest.MonkeyPatch) -> None:
    pickscore = text2image_adapter.get_metric('PickScore')

    def reject_unsupported_model(self: Metric, model: str) -> None:
        assert model == 'unsupported'
        raise AssertionError

    monkeypatch.setattr(pickscore, '_init_once', reject_unsupported_model)
    config = TaskConfig(
        model='test',
        datasets=['general_t2i'],
        dataset_args={'general_t2i': {'metric_list': [{'PickScore': {'model': 'unsupported'}}]}},
    )
    adapter = get_benchmark('general_t2i', config)
    sample = adapter.record_to_sample({'prompt': 'gray', 'image_path': 'unused.png'})
    review = adapter.calculate_metrics(TaskState(model='test', sample=sample, completed=True))

    assert review.score.status is ScoreStatus.EXCLUDED
    assert review.score.metadata['metric_errors'] == {'pick_score': 'AssertionError'}


def test_drivel_writing_withholds_the_primary_when_no_judge_verdict_was_usable() -> None:
    report = _generate_report('drivel_writing', [_sample_score({'bert_score': 0.8})])

    judge, bert = (next(metric for metric in report.metrics if metric.identity.name == name)
                   for name in ('judge_score', 'bert_score'))
    # The judge rows stay as num=0 diagnostics, but their 0.0 is not presented as the run's score.
    assert (judge.num, judge.score, bert.num, bert.score) == (0, 0.0, 1, 0.8)
    assert report.primary_metric_identity is None
    assert report.score is None
    assert report.primary_metric_unavailable_reason == (
        f'No sample was scored for the primary metric {judge.identity.key}.'
    )
    assert Report.model_validate(report.model_dump(mode='json')).score is None
    # Without a primary, the sample count must not depend on which metric is listed first.
    assert report.num == 1
    report.metrics.reverse()
    assert report.num == 1


def test_drivel_writing_keeps_a_genuine_zero_judge_score_as_the_primary() -> None:
    report = _generate_report('drivel_writing', [_sample_score({'judge_score': 0.0, 'bert_score': 0.8})])

    assert report.primary_metric is not None
    assert report.primary_metric.identity.name == 'judge_score'
    assert (report.primary_metric.num, report.score) == (1, 0.0)
    assert report.primary_metric_unavailable_reason is None
