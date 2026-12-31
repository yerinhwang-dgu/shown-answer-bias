# Shown-answer bias in LLM-generated rubrics

Code and data for "Measuring and mitigating shown-answer bias in LLM-generated rubrics for open-ended evaluation".

An LLM that writes a grading rubric after seeing one answer tends to turn incidental details of that answer into requirements. This repository contains the tasks, the prompts, and the code that writes the rubrics, grades answers with them, and computes the measures in the paper.

## Contents

| Path | Content |
| --- | --- |
| `data/tasks.jsonl` | 160 tasks in ten domains, each with three good answers |
| `data/natural_ids.json` | IDs of the 120 HealthBench and PRBench questions |
| `configs/models.json` | Settings of the 24 model configurations |
| `src/prompts.py` | Prompts |
| `src/client.py` | Model calls |
| `src/run.py` | Stages of the experiment |
| `src/rubric.py` | Rubric parsing and detection of required details |
| `src/evaluate.py` | Measures and bootstrap intervals |
| `src/prepare_natural.py` | Download of the HealthBench and PRBench questions |

The three answers to a task share the sentences in `core`. `A`, `B`, and `C` list the three details of each answer, and `pattern` is a regular expression that finds the detail in a criterion. The incomplete answer is the answer named in `fixed_side` without the core sentence at index `omitted`. The published prompts also show the answer in `fixed_side`. `balanced` marks the 78 tasks of the quality-balanced subset. People and companies in the tasks are fictional.

The paper averages results within each model `family` and then over families, separately for each `group`.

## Setup

The code was tested with Python 3.12.

```
pip install -r requirements.txt
python src/prepare_natural.py
```

Configurations with `"api": "vllm"` need a local server. We used vLLM 0.10.1.

```
vllm serve Qwen/Qwen3-32B --max-model-len 16384 --enable-prefix-caching --seed 0
```

Mistral Small 3.2 also needs `--tokenizer-mode mistral --config-format mistral --load-format mistral`. The other configurations read `OPENROUTER_API_KEY` or `ANTHROPIC_API_KEY`.

## Usage

```
python src/run.py <stage> <model> --base-url http://localhost:8000/v1
```

Run the stages in the order below. Finish a stage for all of its models before the next one, because later stages read the earlier replies. The names of the models are in `configs/models.json`, and the groups in the table are defined in `src/data.py`.

| Stage | Models | Purpose |
| --- | --- | --- |
| `rubrics` | all | Rubrics with no answer, one answer, the fairness instruction, the reference label, and two answers |
| `need` | all | Estimated need of each sentence |
| `published` | `NATURAL_MODELS` | Rubrics with the RaR and RRD prompts |
| `self_ratings` | `REMEDY_MODELS` | Estimated need of each criterion |
| `samples` | `REMEDY_MODELS` | Five sampled answers per task |
| `sample_grades` | `REMEDY_MODELS` | Grades of the sampled answers |
| `grades` | `GRADERS` | Grades of the good and incomplete answers |
| `natural_answers` | `NATURAL_MODELS` | Answers to the HealthBench and PRBench questions |
| `natural_rubrics` | `NATURAL_MODELS` | Rubrics with no answer and with each of these answers |
| `natural_grades` | `GRADERS` | Grades of these answers, also with the expert rubrics |

Replies are saved in `outputs/<model>/<stage>.jsonl`. A stopped run continues where it ended. To compute the measures, run

```
python src/evaluate.py llama-3.3-70b
python src/evaluate.py natural
```

The first command prints the measures of one model for every condition and remedy, and the second prints the exposure and authorship effects and the agreement with the expert rubrics.

## Sources

- [HealthBench](https://huggingface.co/datasets/openai/healthbench) (MIT) and [PRBench](https://huggingface.co/datasets/ScaleAI/PRBench) (CC BY 4.0). Their text is not included here.
- `RAR` and `RRD` in `src/prompts.py` are the prompts published in the appendices of [Rubrics as Rewards](https://arxiv.org/abs/2507.17746) and [RRD](https://arxiv.org/abs/2602.05125) (both CC BY 4.0). Only the slots for the question and the answers were filled in.

## License

The code is released under the [MIT License](LICENSE). The tasks and answers in `data/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The published prompts listed under Sources keep their original license.
