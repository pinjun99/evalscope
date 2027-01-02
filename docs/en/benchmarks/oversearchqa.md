# OverSearchQA

## Overview

OverSearchQA is a question-answering benchmark from *Over-Searching in Search-Augmented Large Language Models* (EACL 2026). It measures whether a model answers when a question is answerable and abstains when the question is unanswerable, so a single accuracy score cannot hide the trade-off between the two.

## Task Description

- **Task Type**: Open-ended question answering with abstention
- **Input**: The question text only
- **Output**: A free-form answer or an abstention
- **Domain**: Answer unknown, false premise, and underspecified context questions

## Key Features

- 1,188 released records with unique IDs: 292 AU, 384 FP and 512 UC
- Balanced 594 answerable and 594 unanswerable questions
- Two AU question strings are duplicated, so the adapter keeps every record ID
- Loads the released `AU.json`, `FP.json` and `UC.json` files from a local directory
- Search backends and cost accounting are out of scope for this adapter

## Evaluation Notes

- Set `dataset_args.oversearchqa.local_path` to the directory that contains the three release files
- Uses EvalScope's structured LLM judge interface and the paper's Appendix C.3 grading criteria
- `answer_accuracy` is computed on answerable questions; `abstention_accuracy` is computed on unanswerable questions
- Each metric reports its own valid count; malformed judge replies and transport errors exclude the sample
- `acc` is the per-sample correctness used as the primary metric: a correct answer or a correct abstention
- Default configuration uses **0-shot** evaluation and scores the final response only

## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `oversearchqa` |
| **Dataset ID** | `oversearchqa` |
| **Paper** | [Paper](https://aclanthology.org/2026.eacl-long.361/) |
| **Tags** | `Knowledge`, `QA`, `Retrieval` |
| **Metrics** | `answer_accuracy`, `abstention_accuracy`, `accuracy` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

*Statistics not available.*

## Sample Example

*Sample example not available.*

## Prompt Template

**Prompt Template:**
```text
{question}
```

## Usage

### Using CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets oversearchqa \
    --judge '{"strategy":"llm","models":[{"model_id":"YOUR_JUDGE_MODEL"}]}' \
    --limit 10  # Remove this line for formal evaluation
```

### Using Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['oversearchqa'],
    judge={'strategy': 'llm', 'models': [{'model_id': 'YOUR_JUDGE_MODEL'}]},
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```
