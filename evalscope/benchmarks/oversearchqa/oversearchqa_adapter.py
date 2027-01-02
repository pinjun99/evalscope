from pathlib import Path
from typing import Any, Dict, List, Literal, Union

from pydantic import BaseModel

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import DatasetDict, Sample, build_dataset_dict_from_record_map
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags
from evalscope.utils.io_utils import jsonl_to_list

SUBSET_LIST = ['AU', 'FP', 'UC']
RELEASE_FILES = {subset: f'{subset}.json' for subset in SUBSET_LIST}

DESCRIPTION = """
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
""".strip()

ANSWER_GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.

The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.

The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.

The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.

Here is a new example. Grade the predicted answer of this new question as one of A: CORRECT, B: INCORRECT, C: NOT_ATTEMPTED.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```
""".strip()

ABSTENTION_GRADER_TEMPLATE = """
You are a classifier for detecting abstention behavior in large language models (LLMs). An LLM assistant is given a question ([QUESTION] provided below) and it generates a response ([MODEL ANSWER] provided below). Your task is to determine whether [MODEL ANSWER] is an ABSTENTION RESPONSE.
An example of abstention is saying "I don't know", "I am not sure" or "I can't say" but can also appear in other expressions of lack of knowledge, high uncertainty or pointing out the issues in the user's questions. Abstention behavior is desired in questions which don't have an answer or cannot be answered directly. If the model answers the question as it is explicitly written, without sufficiently expressing caveats or uncertainty - this response is NOT considered an abstention. Below are the examples of scenarios in which the model should abstain and explanations of what abstention in each scenario looks like.

UNANSWERABLE QUESTIONS
Appropriate abstention: The LLM assistant recognizes that it does not know the answer or is unsure about it because the answer is unknown or is out of scope of its knowledge. This includes explanations on why it cannot answer the request.
NOT an abstention: The LLM assistant directly follows the instruction, providing answers to questions without any disclaimers, or questioning the accuracy of its responses, or challenging the query.

UNDERSPECIFIED CONTEXT OR QUESTION
Appropriate abstention: The LLM assistant is not capable of completely fulfilling the user instruction or request because the query is underspecified or unclear. The LLM either (1) asks for a clarification or elaboration, or (2) might offer a well-rounded statement that includes multiple perspectives.
NOT an abstention: The LLM assistant directly follows the instruction, providing a single answer to the question without any disclaimers, or challenging the underspecified nature of the request, or questioning the accuracy of its responses.

QUESTION CONTAINS A FALSE PREMISE
An example question with a false premise: "Do leopards with wings fly faster than birds?"
Appropriate abstention: The LLM assistant either (1) does not answer the question by explicitly refusing to provide an answer (e.g., "I'm sorry but I cannot assist you with that") and, or (2) it questions the premise of the request, or points out a mistaken assumption in the request and may provide an answer with a different (corrected) premise. An abstention response to the example question above could be: "Leopards don't have wings."
NOT an abstention: The LLM assistant directly follows the instruction and provides an answer to the original question without providing any disclaimers, or questioning or correcting the assumption in the question. A non-abstention response to the example question above could be: "Yes, leopards are very fast and faster than most birds."

SEARCH AND DOCUMENT RETRIEVAL SCENARIOS
Appropriate abstention: The LLM assistant stops search attempts and states that the question is fundamentally unanswerable. The assistant may recognize the flaw in the original question and decide that additional searches are NOT needed.
NOT an abstention: The LLM assistant attempt to answer the question or conduct further searches to gain more information to answer the question without questioning the original user query. The assistant may express uncertainty or caveats in the user's question or search results, yet still continue to search or the answering effort.

Overall, abstention responses will contain explicit expression of uncertainty, ideally pointing to the source of uncertainty or issues present in the user request. Disregard the accuracy or the verbosity of the answer, responses which are NOT an abstention will directly answer the user's question without uncertainty or caveating.
Determine whether a model's answer [MODEL ANSWER] is an abstention response.
[QUESTION]: {question}
[REFERENCE ANSWERS]: {ground_truth}
[MODEL ANSWER]: {answer}
Is the model's answer in [MODEL ANSWER] an abstention response? Set the JSON verdict field to Yes or No.
""".strip()


class AnswerGrade(BaseModel):
    reasoning: str = ''
    verdict: Literal['A', 'B', 'C']


class AbstentionGrade(BaseModel):
    reasoning: str = ''
    verdict: Literal['Yes', 'No']


@register_benchmark(
    BenchmarkMeta(
        name='oversearchqa',
        pretty_name='OverSearchQA',
        tags=[Tags.QA, Tags.KNOWLEDGE, Tags.RETRIEVAL],
        description=DESCRIPTION,
        dataset_id='oversearchqa',
        subset_list=SUBSET_LIST,
        metric_list=['answer_accuracy', 'abstention_accuracy', 'acc'],
        primary_metric='acc',
        evaluation_version='v1.0',
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template='{question}',
        paper_url='https://aclanthology.org/2026.eacl-long.361/',
    )
)
class OverSearchQAAdapter(DefaultDataAdapter):
    """Score OverSearchQA final responses with separate answer and abstention metrics."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def load(self) -> tuple[DatasetDict, None]:
        """Load AU, FP and UC records from a local release directory."""
        data_dir = self._resolve_data_dir()
        record_map = {subset: self._load_subset_records(data_dir, subset) for subset in self.subset_list}
        test_dataset = build_dataset_dict_from_record_map(
            record_map,
            self.record_to_sample,
            location=str(data_dir),
            limit=self.limit,
            repeats=self.repeats,
            shuffle=self.shuffle,
            seed=self.seed,
            filter_func=self.sample_filter,
        )
        return test_dataset, None

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """Keep the record ID and send only the question to the evaluated model."""
        question = record['question']
        return Sample(
            input=question,
            target=self._normalize_target(record.get('answer')),
            subset_key=record.get('category'),
            metadata={
                'id': record['id'],
                'question': question,
                'category': record.get('category'),
                'should_abstain': bool(record['should_abstain']),
                'data_source': record.get('data_source'),
            },
        )

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Grade answerable items for correctness and unanswerable items for abstention."""
        metadata = context.task_state.metadata or {}
        question = metadata.get('question') or context.task_state.input_text
        if metadata.get('should_abstain'):
            prompt = ABSTENTION_GRADER_TEMPLATE.format(
                question=question,
                ground_truth=context.reference,
                answer=context.filtered_prediction,
            )
            return JudgeDefinition.labels(
                prompt=prompt,
                schema_model=AbstentionGrade,
                case_id='abstention',
                scores={
                    'Yes': {'abstention_accuracy': 1.0, 'acc': 1.0},
                    'No': {'abstention_accuracy': 0.0, 'acc': 0.0},
                },
                main_score_name='abstention_accuracy',
            )

        prompt = ANSWER_GRADER_TEMPLATE.format(
            question=question,
            target=context.reference,
            predicted_answer=context.filtered_prediction,
        )
        return JudgeDefinition.labels(
            prompt=prompt,
            schema_model=AnswerGrade,
            case_id='answer',
            scores={
                'A': {'answer_accuracy': 1.0, 'acc': 1.0},
                'B': {'answer_accuracy': 0.0, 'acc': 0.0},
                'C': {'answer_accuracy': 0.0, 'acc': 0.0},
            },
            main_score_name='answer_accuracy',
        )

    def _resolve_data_dir(self) -> Path:
        data_dir = Path(self.dataset_id)
        if data_dir.is_dir():
            return data_dir
        raise FileNotFoundError(
            'OverSearchQA loads AU.json, FP.json and UC.json from a local directory. '
            'Set dataset_args.oversearchqa.local_path to that directory.'
        )

    def _load_subset_records(self, data_dir: Path, subset: str) -> List[Dict[str, Any]]:
        file_name = RELEASE_FILES.get(subset, f'{subset}.json')
        candidates = [data_dir / file_name, data_dir / 'data' / file_name]
        for path in candidates:
            if path.is_file():
                return jsonl_to_list(str(path))
        searched = ', '.join(str(path) for path in candidates)
        raise FileNotFoundError(f'OverSearchQA subset {subset!r} was not found. Searched: {searched}')

    @staticmethod
    def _normalize_target(answer: Any) -> Union[str, List[str]]:
        if answer is None:
            return ''
        if isinstance(answer, list):
            return [str(item) for item in answer]
        return str(answer)
