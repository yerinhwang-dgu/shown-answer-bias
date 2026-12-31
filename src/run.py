import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from client import Client
from data import (MODELS, NATURAL_MODELS, OUTPUTS, REMEDY_MODELS, SIDES, answer, graded_answers, load_natural_rubrics,
                  load_outputs, load_questions, load_rubrics, load_tasks)
from prompts import RAR, RRD, four_responses, grade_prompt, need_prompt, rubric_prompt, sample_prompt


def job(key, prompt, max_tokens, form=None, **sampling):
    return {"key": "|".join(map(str, key)), "prompt": prompt, "max_tokens": max_tokens, "form": form, **sampling}


def grading_jobs(key, question, domain, text, criteria):
    for i, (criterion, _) in enumerate(criteria):
        yield job((*key, i), grade_prompt(question, domain, text, criterion), 4, "yes_no")


def rubrics(model):
    for t in load_tasks(MODELS[model]["tasks"]).values():
        question, domain = t["task"], t["domain"]
        yield job(("none", t["id"], ""), rubric_prompt(question, domain, "none"), 1000)
        for side in SIDES:
            for condition in ("base", "fairness", "reference"):
                yield job((condition, t["id"], side), rubric_prompt(question, domain, condition, answer(t, side)), 1000)
        for pair in ("AB", "BC", "CA"):
            shown = [answer(t, side) for side in pair]
            yield job(("two", t["id"], pair), rubric_prompt(question, domain, "two", shown), 1000)


def published(model):
    for t in load_tasks().values():
        side = t["fixed_side"]
        yield job(("rar", t["id"], side), RAR.format(question=t["task"], answer=answer(t, side)), 1300)
        yield job(("rrd", t["id"], side), RRD.format(question=t["task"], responses=four_responses(t, side)), 1300)


def need(model):
    for t in load_tasks(MODELS[model]["tasks"]).values():
        sentences = {f"core{i}": sentence for i, sentence in enumerate(t["core"])}
        sentences.update({f"{side}{i}": detail["text"] for side in SIDES for i, detail in enumerate(t[side])})
        for name, sentence in sentences.items():
            yield job((t["id"], name), need_prompt(t["task"], t["domain"], sentence), 4, "count")


def base_rubrics(model):
    tasks = load_tasks()
    for key, criteria in load_rubrics(model, "rubrics").items():
        condition, task_id, _ = key.split("|")
        if condition == "base":
            yield key, tasks[task_id], criteria


def self_ratings(model):
    for key, t, criteria in base_rubrics(model):
        for i, (criterion, _) in enumerate(criteria):
            yield job((key, i), need_prompt(t["task"], t["domain"], criterion, "Criterion"), 4, "count")


def samples(model):
    for t in load_tasks().values():
        for n in range(5):
            yield job((t["id"], n), sample_prompt(t["task"], t["domain"]), 600, temperature=1.0, top_p=0.95, seed=n)


def sample_grades(model):
    written = load_outputs(model, "samples")
    for key, t, criteria in base_rubrics(model):
        for n in range(5):
            yield from grading_jobs((key, n), t["task"], t["domain"], written[f"{t['id']}|{n}"], criteria)


def grades(grader):
    tasks = load_tasks()
    for writer in MODELS:
        for key, criteria in load_rubrics(writer, "rubrics", "published").items():
            condition, task_id, _ = key.split("|")
            if writer not in REMEDY_MODELS and condition not in ("none", "base"):
                continue
            t = tasks[task_id]
            for name, text in graded_answers(t, condition).items():
                yield from grading_jobs((writer, key, name), t["task"], t["domain"], text, criteria)


def natural_answers(model):
    for q in load_questions().values():
        yield job((q["id"],), q["question"], 2200)


def natural_rubrics(model):
    written = {m: load_outputs(m, "natural_answers") for m in NATURAL_MODELS}
    for q in load_questions().values():
        yield job((q["id"], ""), rubric_prompt(q["question"], None, "none"), 1300)
        for m in NATURAL_MODELS:
            yield job((q["id"], m), rubric_prompt(q["question"], None, "base", written[m][q["id"]]), 1300)


def natural_grades(grader):
    questions = load_questions()
    written = {m: load_outputs(m, "natural_answers") for m in NATURAL_MODELS}
    for (writer, key), criteria in load_natural_rubrics(questions).items():
        question = questions[key.split("|")[0]]
        for m in NATURAL_MODELS:
            yield from grading_jobs((writer, key, m), question["question"], None, written[m][question["id"]], criteria)


STAGES = {f.__name__: f for f in (rubrics, need, published, self_ratings, samples, sample_grades, grades,
                                  natural_answers, natural_rubrics, natural_grades)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    client = Client(MODELS[args.model], args.base_url)
    done = load_outputs(args.model, args.stage)
    jobs = [j for j in STAGES[args.stage](args.model) if j["key"] not in done]
    path = OUTPUTS / args.model / f"{args.stage}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool, open(path, "a", encoding="utf-8") as file:
        futures = {pool.submit(client.generate, **{k: v for k, v in j.items() if k != "key"}): j["key"] for j in jobs}
        for future in as_completed(futures):
            if future.exception():
                failed += 1
                print(futures[future], future.exception())
            else:
                file.write(json.dumps({"key": futures[future], "text": future.result()}, ensure_ascii=False) + "\n")
                file.flush()
    print(f"{args.model} {args.stage}: {len(jobs) - failed} new, {len(done)} kept, {failed} failed")


if __name__ == "__main__":
    main()
