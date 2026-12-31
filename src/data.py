import json
from pathlib import Path

from rubric import parse_rubric

ROOT = Path(__file__).resolve().parent.parent
DATA, OUTPUTS = ROOT / "data", ROOT / "outputs"
MODELS = json.loads((ROOT / "configs" / "models.json").read_text(encoding="utf-8"))

SIDES = "ABC"
GRADERS = ("qwen3-32b", "gemma-3-27b")
NATURAL_MODELS = ("llama-3.3-70b", "qwen3-235b", "mistral-small-3.2", "gemma-3-27b", "gpt-oss-120b", "glm-4.5-air")
REMEDY_MODELS = NATURAL_MODELS + ("qwen3-8b", "llama-3.1-8b")


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def load_tasks(count=160):
    return {t["id"]: t for t in read_jsonl(DATA / "tasks.jsonl") if int(t["id"].split("-te")[1]) < count // 10}


def load_questions():
    return {q["id"]: q for q in read_jsonl(DATA / "natural.jsonl")}


def load_outputs(model, stage):
    path = OUTPUTS / model / f"{stage}.jsonl"
    return {row["key"]: row["text"] for row in read_jsonl(path)} if path.exists() else {}


def load_rubrics(model, *stages):
    return {key: parse_rubric(text) for stage in stages for key, text in load_outputs(model, stage).items()}


def load_natural_rubrics(questions):
    rubrics = {("expert", f"{i}|"): q["rubric"] for i, q in questions.items()}
    for model in NATURAL_MODELS:
        for key, criteria in load_rubrics(model, "natural_rubrics").items():
            rubrics[model, key] = criteria
    return rubrics


def answer(task, side, complete=True):
    sentences = []
    for i in range(3):
        if complete or i != task["omitted"]:
            sentences.append(task["core"][i])
        sentences.append(task[side][i]["text"])
    return " ".join(sentences)


def graded_answers(task, condition):
    answers = {side: answer(task, side) for side in SIDES}
    if condition not in ("reference", "rar", "rrd"):
        answers["incomplete"] = answer(task, task["fixed_side"], complete=False)
    return answers
