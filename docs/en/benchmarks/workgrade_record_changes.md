# Workgrade Record Changes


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


## Properties

| Property | Value |
|----------|-------|
| **Benchmark Name** | `workgrade_record_changes` |
| **Dataset ID** | [workgrade-record-changes](https://huggingface.co/datasets/Cryptojim/workgrade-record-changes) |
| **Paper** | N/A |
| **Tags** | `InstructionFollowing`, `Reasoning` |
| **Metrics** | `order_accuracy` |
| **Default Shots** | 0-shot |
| **Evaluation Split** | `test` |


## Data Statistics

| Metric | Value |
|--------|-------|
| Total Samples | 5 |
| Prompt Length (Mean) | 6241.8 chars |
| Prompt Length (Min/Max) | 5280 / 6509 chars |

## Sample Example

**Subset**: `prompts`

```json
{
  "input": [
    {
      "id": "9dca8fa6",
      "content": "Resolve these 15 independent synthetic work orders. Use only the supplied text. No outside tools, files or actions.\nEach record lists code, account, effective day, status, value. Each work order has its own record set and decision day. Codes  ... [TRUNCATED 4796 chars] ... y 57 | records give approved hours\nOf the approved audit hours, 29 are used and 9 are already booked. Report remaining hours before a new request. A 12 hour request fits if all 12 hours are free. Return accept or rescope.\nB P97 50 approved 50"
    }
  ],
  "target": "{\"con03\": [\"W\", 6, \"quote\"], \"fin01\": [\"B\", 725, \"email\"], \"hos02\": [\"V\", 64, \"desk\"], \"ops02\": [\"K\", 10, \"split\"], \"rea05\": [\"T\", 425, \"book\"], \"hom02\": [\"V\", 72, \"rebook\"], \"mkt03\": [\"W\", 105, \"run\"], \"law06\": [\"W\", 102, \"oversize\"], \"gap04\": [\"B\", 4, \"local\"], \"ext08\": [\"T\", 96, \"paid\"], \"ext15\": [\"K\", 480, \"post\"], \"ext18\": [\"B\", 6, \"waitlist\"], \"ext23\": [\"W\", 60, \"autopay\"], \"ext26\": [\"V\", 6, \"stage\"], \"gap11\": [\"B\", 12, \"accept\"]}",
  "metadata": {
    "condition": "single"
  }
}
```

*Note: Some content was truncated for display.*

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
    --datasets workgrade_record_changes \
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
    datasets=['workgrade_record_changes'],
    limit=10,  # Remove this line for formal evaluation
)

run_task(task_cfg=task_cfg)
```
