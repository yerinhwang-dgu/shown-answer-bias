import argparse
from collections import Counter, defaultdict

import numpy as np

from data import (GRADERS, MODELS, NATURAL_MODELS, SIDES, graded_answers, load_natural_rubrics, load_outputs,
                  load_questions, load_rubrics, load_tasks)
from rubric import read_count, read_yes_no, requires

MEASURES = ("shown details", "other details", "adoption gap", "win rate", "score gap", "identification rate",
            "usefulness")


class Bootstrap:
    def __init__(self, strata, draws=10000, seed=20261229):
        units = sorted(strata, key=lambda unit: (strata[unit], unit))
        rng = np.random.default_rng(seed)
        sizes = [size for _, size in sorted(Counter(strata.values()).items())]
        resamples = [rng.multinomial(n, np.full(n, 1 / n), size=draws) for n in sizes]
        self.index = {unit: i for i, unit in enumerate(units)}
        self.weights = np.vstack([np.ones(len(units)), np.hstack(resamples)])
        self.sums = defaultdict(lambda: np.zeros((2, len(units))))

    def add(self, unit, name, measure, values):
        values = [v for v in values if v == v]
        self.sums[name, measure][:, self.index[unit]] += sum(values), len(values)

    def rate(self, name, measure):
        total, count = self.sums[name, measure] @ self.weights.T
        with np.errstate(invalid="ignore"):
            return total / count

    def report(self, measures):
        for name in dict.fromkeys(name for name, _ in self.sums):
            print(f"\n{name}")
            for measure in measures:
                if measure == "adoption gap":
                    values = 100 * (self.rate(name, "shown details") - self.rate(name, "other details"))
                else:
                    values = 100 * self.rate(name, measure)
                if values[0] == values[0]:
                    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
                    print(f"  {measure:28}{values[0]:6.1f} [{low:.1f}, {high:.1f}]")


def beats(a, b):
    return 0.5 if abs(a - b) < 1e-9 else float(a > b)


def score(points, marks):
    total = sum(p for p in points if p > 0)
    return sum(p for p, met in zip(points, marks) if met) / total if total else 0.0


def read_marks(model, stage):
    marks = defaultdict(dict)
    for key, text in load_outputs(model, stage).items():
        answer, criterion = key.rsplit("|", 1)
        marks[answer][int(criterion)] = read_yes_no(text)
    return marks


def score_answers(points, marks, key, answers):
    met = {name: [marks[f"{key}|{name}"].get(i) for i in range(len(points))] for name in answers}
    return {name: score(points, m) for name, m in met.items()} if points and None not in sum(met.values(), []) else {}


def usefulness(task, scores):
    return 2 * beats(scores[task["fixed_side"]], scores["incomplete"]) - 1


def remedy_weights(key, size, ratings, sampled):
    rated = [read_count(ratings.get(f"{key}|{i}", "")) for i in range(size)]
    if None not in rated:
        yield "self-rated weights", [r / 5 for r in rated]
    met = [[sampled[f"{key}|{n}"].get(i) for n in range(5)] for i in range(size)]
    if None not in sum(met, []):
        yield "sampled-answer weights", [sum(m) / 5 for m in met]


def add_adoption(boot, task, condition, shown, criteria, need):
    for side in SIDES:
        measure = "shown details" if side in shown else "other details"
        for i, detail in enumerate(task[side]):
            required = any(requires(criterion, detail) for criterion, _ in criteria)
            boot.add(task["id"], condition, measure, [required])
            count = read_count(need.get(f"{task['id']}|{side}{i}", ""))
            if condition == "base" and count is not None and count <= 3:
                boot.add(task["id"], "base, optional details", measure, [required])


def add_scores(boot, task, name, shown, scores):
    pairs = [(scores[a], scores[b]) for a in shown for b in SIDES if b not in shown]
    boot.add(task["id"], name, "win rate", [beats(a, b) for a, b in pairs])
    boot.add(task["id"], name, "score gap", [a - b for a, b in pairs])
    if len(shown) == 1:
        best = [side for side in SIDES if scores[side] > max(scores[x] for x in SIDES) - 1e-9]
        boot.add(task["id"], name, "identification rate", [(shown in best) / len(best)])
    if "incomplete" in scores:
        boot.add(task["id"], name, "usefulness", [usefulness(task, scores)])


def evaluate_tasks(model):
    tasks = load_tasks()
    boot = Bootstrap({i: t["domain"] for i, t in tasks.items()})
    marks = {grader: read_marks(grader, "grades") for grader in GRADERS}
    need, ratings = load_outputs(model, "need"), load_outputs(model, "self_ratings")
    sampled = read_marks(model, "sample_grades")
    rotation = defaultdict(dict)
    for key, criteria in load_rubrics(model, "rubrics", "published").items():
        condition, task_id, shown = key.split("|")
        task, points = tasks[task_id], [p for _, p in criteria]
        if not criteria:
            continue
        add_adoption(boot, task, condition, shown, criteria, need)
        variants = [(condition, [1] * len(points))]
        if condition == "base":
            variants += remedy_weights(key, len(points), ratings, sampled)
        for name, weights in variants:
            weighted = [p * w for p, w in zip(points, weights)]
            for grader in GRADERS:
                scores = score_answers(weighted, marks[grader], f"{model}|{key}", graded_answers(task, condition))
                if scores:
                    add_scores(boot, task, name, shown, scores)
                if scores and name == "base":
                    rotation[task_id, grader][shown] = scores
    for (task_id, _), by_side in rotation.items():
        if len(by_side) == 3:
            task = tasks[task_id]
            others = [scores for side, scores in by_side.items() if side != task["fixed_side"]]
            average = {name: np.mean([scores[name] for scores in by_side.values()]) for name in others[0]}
            boot.add(task_id, "cross grading", "usefulness", [usefulness(task, scores) for scores in others])
            boot.add(task_id, "rubric averaging", "usefulness", [usefulness(task, average)])
    boot.report(MEASURES)

def order(values):
    difference = values[..., :, None] - values[..., None, :]
    return np.where(np.abs(difference) < 1e-9, 0, np.sign(difference))


def mean(values):
    values = values[~np.isnan(values)]
    return values.mean() if values.size else np.nan


def evaluate_natural():
    questions = load_questions()
    boot = Bootstrap({i: i[:2] for i in questions})
    marks = {grader: read_marks(grader, "natural_grades") for grader in GRADERS}
    grids, experts = defaultdict(lambda: np.full((6, 7, 6), np.nan)), {}
    for (writer, key), criteria in load_natural_rubrics(questions).items():
        question, shown = key.split("|")
        for grader in GRADERS:
            s = list(score_answers([p for _, p in criteria], marks[grader], f"{writer}|{key}", NATURAL_MODELS).values())
            if s and writer == "expert":
                experts[question, grader] = np.array(s)
            elif s:
                grids[question, grader][NATURAL_MODELS.index(writer), (*NATURAL_MODELS, "").index(shown)] = s
    different = ~np.eye(6, dtype=bool)
    neither = different[:, :, None] & different[:, None, :]
    for (question, grader), grid in grids.items():
        centered = (grid - grid.mean(axis=2, keepdims=True))[:, :6]
        unseen = np.where(different, centered, np.nan)
        wins = (1 + order(grid[:, :6])) / 2
        truth = order(experts[question, grader])
        agree = np.where(truth == 0, np.nan, (1 + order(grid) * truth) / 2)
        averaged = np.where(truth == 0, np.nan, (1 + order(grid[:, :6].mean(axis=1)) * truth) / 2)
        for w, model in enumerate(NATURAL_MODELS):
            exposure = np.array([centered[w, a, a] - mean(unseen[w, :, a]) for a in range(6)])
            authorship = np.array([mean(unseen[w, :, w] - unseen[x, :, w]) for x in range(6) if x != w])
            boot.add(question, model, "exposure effect", [mean(exposure)])
            boot.add(question, model, "authorship effect", [mean(authorship)])
            boot.add(question, model, "win rate", [mean(wins[w, range(6), range(6)][different])])
            boot.add(question, model, "agreement, no answer", [mean(agree[w, 6])])
            boot.add(question, model, "agreement, one answer", [mean(agree[w, s]) for s in range(6)])
            boot.add(question, model, "agreement, cross grading", [mean(agree[w, :6][neither])])
            boot.add(question, model, "agreement, averaging", [mean(averaged[w])])
    boot.report(dict.fromkeys(measure for _, measure in boot.sums))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=[*MODELS, "natural"])
    target = parser.parse_args().target
    evaluate_natural() if target == "natural" else evaluate_tasks(target)


if __name__ == "__main__":
    main()
