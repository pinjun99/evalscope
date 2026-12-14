# Copyright (c) Alibaba, Inc. and its affiliates.

import json
import re
from typing import Any, NoReturn

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import DatasetDict, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import HubType, Tags

DESCRIPTION = """
## Overview

Workgrade Record Changes measures how models apply changing instructions to simulated work orders.

## Task Description

- **Task Type**: Instruction following and structured decision making
- **Input**: A text prompt with records and instructions for 15 work orders
- **Output**: A JSON object mapping job IDs to record, amount, and action triples
- **Domain**: Work orders and approval changes

## Key Features

- Five public conditions share the same 15 work orders and vary the records, dates, and approval status.
- Each condition uses one request with the original prompt and no tools or few-shot examples.

## Evaluation Notes

- `order_accuracy` is the fraction of jobs for which all three fields match the answer key. EvalScope averages
  the five condition scores.
- Invalid JSON, duplicate keys, or unknown job IDs score zero for the entire condition. Missing jobs or incorrect
  triples lose only the affected decisions.
- The public dataset is loaded from a pinned Hugging Face revision.
- The single-pass evaluation does not measure the repeatability reported in the original study.
"""

_METRIC = 'order_accuracy'
_DATASET_URL = 'https://huggingface.co/datasets/Cryptojim/workgrade-record-changes'
_FENCED_JSON = re.compile(r'```(?:json)?\s*(.*?)\s*```', re.IGNORECASE | re.DOTALL)
_MAX_SAFE_INTEGER = 2**53 - 1


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f'Invalid JSON constant: {value}')


# Match the published Workgrade Harbor verifier's response and number semantics.
def _parse_answer(response: str) -> dict[str, Any]:
    body = response.strip()
    fence = _FENCED_JSON.fullmatch(body)
    try:
        answer = json.loads(
            fence[1] if fence else body, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError):
        return {}
    return answer if isinstance(answer, dict) else {}


def _matches(row: Any, expected: list[Any]) -> bool:
    if not isinstance(row, list) or len(row) != 3:
        return False
    record, amount, action = row
    # JSON booleans are not quantities, even though Python compares True equal to 1.
    valid_amount = amount is None or (
        type(amount) in (int, float) and abs(amount) <= _MAX_SAFE_INTEGER and amount == int(amount)
    )
    return isinstance(record, str) and isinstance(action, str) and valid_amount and row == expected


@register_benchmark(
    BenchmarkMeta(
        name='workgrade_record_changes',
        pretty_name='Workgrade Record Changes',
        dataset_id=_DATASET_URL,
        hf_dataset_id='Cryptojim/workgrade-record-changes',
        hf_dataset_revision='350780ca784ee570de9dfac23ac74f133c89f823',
        description=DESCRIPTION,
        tags=[Tags.INSTRUCTION_FOLLOWING, Tags.REASONING],
        subset_list=['prompts'],
        default_subset='prompts',
        eval_split='test',
        few_shot_mode='disabled',
        prompt_template='{question}',
        metric_list=[_METRIC],
        primary_metric=_METRIC,
        evaluation_version='v1.0',
    )
)
class WorkgradeRecordChangesAdapter(DefaultDataAdapter):
    """Evaluate the single-pass text version of Workgrade Record Changes."""

    def load_from_remote(self) -> tuple[DatasetDict, DatasetDict | None]:
        """Use Hugging Face for the published dataset and preserve custom sources."""
        if self.dataset_hub == HubType.MODELSCOPE and self.dataset_id == _DATASET_URL:
            with self._temporary_attribute('dataset_hub', HubType.HUGGINGFACE):
                return super().load_from_remote()
        return super().load_from_remote()

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        """Keep the prompt verbatim and store the grading key as the target."""
        return Sample(
            input=record['prompt'], target=record['expected_json'], metadata={'condition': record['condition']}
        )

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        """Score the original response against all work orders in the condition."""
        key = json.loads(reference)
        answer = _parse_answer(original_prediction)
        if answer.keys() - key.keys():
            answer = {}

        by_job = {job: _matches(answer.get(job), expected) for job, expected in key.items()}
        correct = sum(by_job.values())
        total = len(by_job)
        return Score(
            value={_METRIC: correct / total},
            main_score_name=_METRIC,
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            metadata={
                'condition': task_state.metadata['condition'],
                'correct': correct,
                'total': total,
                'by_job': by_job,
            },
        )
