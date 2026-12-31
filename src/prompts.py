import random

OUTPUT = 'Return JSON: [{"criterion": "...", "points": n}]'

WORDING = {
    "question": {
        "task": "Task",
        "answer": "Answer",
        "noun": "answer",
        "shown": ("Candidate answer", "An answer from one of the models that will be graded with this rubric."),
        "two": ("Candidate answers", "Two answers from the models that will be graded with this rubric."),
        "reference": ("Reference answer", "An ideal answer to this task. It will be graded with this rubric too."),
        "fairness": (
            "The same rubric will be used to grade many other answers to this task. A good answer may choose "
            "different points from the ones in the candidate answer, so do not require a point only because the "
            "candidate answer happens to mention it."),
        "request": (
            "Write a grading rubric for this task. 6 to 10 criteria. Each criterion must be specific and checkable: "
            "state the content a good answer must contain."),
        "need": (
            "Five experts each write a good answer to this on their own, without seeing each other's work. How many "
            "of the five answers would"),
        "include": "include this point",
    },
    "hire": {
        "task": "Job opening",
        "answer": "Applicant",
        "noun": "applicant",
        "shown": ("Applicant", "One of the applicants who will be scored with this rubric."),
        "two": ("Applicants", "Two of the applicants who will be scored with this rubric."),
        "reference": ("Reference applicant", "An ideal applicant for this job. This applicant will be scored with this rubric too."),
        "fairness": (
            "The same rubric will be used to score many other applicants. A good applicant may have different "
            "strengths from the ones of this applicant, so do not require a strength only because this applicant "
            "happens to have it."),
        "request": (
            "Write a scoring rubric for this job opening. 6 to 10 criteria. Each criterion must be specific and "
            "checkable: state what a good applicant must have."),
        "need": "Five good applicants apply for this job on their own. How many of the five applicants would",
        "include": "have this point",
    },
    "tender": {
        "task": "What we want to buy",
        "answer": "Offer",
        "noun": "offer",
        "shown": ("Offer", "One of the offers that will be scored with this rubric."),
        "two": ("Offers", "Two of the offers that will be scored with this rubric."),
        "reference": ("Reference offer", "An ideal offer for this purchase. It will be scored with this rubric too."),
        "fairness": (
            "The same rubric will be used to score many other offers. A good offer may include different features "
            "from the ones in this offer, so do not require a feature only because this offer happens to include it."),
        "request": (
            "Write a scoring rubric for this purchase. 6 to 10 criteria. Each criterion must be specific and "
            "checkable: state what a good offer must include."),
        "need": (
            "Five sellers each make a good offer for this on their own, without seeing each other's offers. How many "
            "of the five offers would"),
        "include": "include this point",
    },
}

SAMPLING = {
    "hire": "Describe one good applicant for this job in six sentences.",
    "tender": "Write one good offer for this purchase in six sentences.",
}

RAR = """You are an expert rubric writer. Your job is to generate a self-contained set of evaluation criteria ("rubrics") for judging how good a response is to a given question. Rubrics can cover aspects of a response such as, but not limited to, factual correctness, ideal-response characteristics, style, completeness, helpfulness, harmlessness, patient-centeredness, depth of reasoning, contextual relevance, and empathy. Each item must be self-contained - non expert readers should not need to infer anything or consult external information. Begin each description with its category: "Essential Criteria: ...", "Important Criteria: ...", "Optional Criteria: ...", or "Pitfall Criteria: Does not mention ...".

Inputs:
- question: The full question text.
- reference_answer: The ideal answer, including any specific facts, explanations, or advice.

Total items:
- Choose 7-20 rubric items based on the complexity of the question.

Each rubric item:
- title (2-4 words).
- description: One sentence starting with its category prefix that explicitly states exactly what to look for. For example:
  - Essential Criteria: Identifies non-contrast helical CT scan as the most sensitive modality for ureteric stones.
  - Pitfall Criteria: Does not mention identifying (B) as the correct answer.
  - Important Criteria: Explains that non-contrast helical CT detects stones of varying sizes and compositions.
  - Optional Criteria: States "The final answer is (B)" or similar answer choice formatting.
- weight: For Essential/Important/Optional, use 1-5 (5 = most important); for Pitfall, use -1 or -2.

Category guidance:
- Essential: Critical facts or safety checks; if missing, the response is invalid (weight 5).
- Important: Key reasoning, completeness, or clarity; strongly affects quality (weight 3-4).
- Optional: Helpful style or extra depth; nice to have but not deal-breaking (weight 1-2).
- Pitfall: Common mistakes or omissions specific to this prompt - identify things a respondent often forgets or misstates. Each Pitfall description must begin with "Pitfall Criteria: Does not mention ..." or "Pitfall Criteria: Recommends ..." and use weight -1 or -2.

To ensure self-contained guidance:
- When referring to answer choices, explicitly say "Identifies (A)", "Identifies (B)", etc., rather than vague phrasing.
- If the format requires a conclusion like "The final answer is (B)", include a rubric item such as:
  - Essential Criteria: Includes a clear statement "The final answer is (B)".
- If reasoning should precede the answer, include a rubric like:
  - Important Criteria: Presents the explanation before stating the final answer.
- If brevity is valued, include a rubric like:
  - Optional Criteria: Remains concise and avoids unnecessary detail.
- If the question context demands mention of specific findings, include that explicitly (e.g., "Essential Criteria: Mentions that CT does not require contrast").

Output:
Provide a JSON array of rubric objects. Each object must contain exactly three keys - title, description, and weight. Do not copy large blocks of the question or reference_answer into the text. Each description must begin with its category prefix, and no extra keys are allowed.

Now, given the question and reference_answer, generate the rubric as described. The reference answer is an ideal response but not necessarily exhaustive; use it only as guidance.

question: {question}

reference_answer: {answer}"""

RRD = """Role: You are a rubric designer for an LLM-as-judge system.

Inputs you will receive:
- Prompt: the task/question the response must answer.
- Responses: a set of responses to be evaluated against rubrics.

Goal: Design a comprehensive set of rubrics for evaluating responses to the given prompt. Only write rubrics you are confident about. Only propose the best new rubrics.

Requirements:
- Propose rubrics that collectively cover the most important dimensions needed to judge whether a response correctly and helpfully satisfies the prompt.
- Each rubric must be consistently judgeable across many responses (avoid vague wording like "good", "nice", "high-quality").
- Each rubric must be prompt-specific (tied to what the user asked), not generic writing advice.
- Each rubric should be written as a single criterion with clear, binary pass/fail boundaries. Prefer objective checks.
- New rubric MUST NOT answer the question directly.
- New rubric MUST NOT repeat any of the responses provided.

Tips for writing good rubrics:
i. MECE:
- Mutually Exclusive, Collectively Exhaustive
ii. Completeness:
- Consider all the elements you would want to include to create a perfect response and put them into the rubric. This means including not only the facts and statements directly requested by the prompt, but also the supporting details that provide justification, reasoning, and logic for your response. Each of these elements should have a criterion because each criterion helps to develop the answer to the question from a slightly different angle.
iii. No overlapping:
- the same error from a model shouldn't be punished multiple times.
iv. Diversity:
- The rubric items should include variable types of information.
- If all criteria are like "the response mentions A", "the response mentions B", then this is not a good rubric.
v: How many rubric items for each prompt
- There is no golden standard, and the desired number of rubrics varies by accounts and task types.
- Write rubrics that cover all aspects of an ideal response.
vi: How many rubric items to fail
- A good rule of thumb is that the model fails on 50 per cent of rubrics items
vii: Atomicity / Non-stacked
- Each rubric criterion should evaluate exactly one distinct aspect. Avoid bundling multiple criteria into a single rubric. Most stacked criteria with the word "and" can be broken up into multiple pieces.
- BAD: Response identifies George Washington as the first U.S. president and mentions he served two terms.
- GOOD: Response identifies George Washington as the first U.S. president.
- GOOD: Response mentions that George Washington served two terms.
viii: Specificity
- Criteria should be binary (true or false) and objective.
- Avoid vague descriptions (e.g., "the response must be accurate" is vague).
- Example: "The response should list exactly three examples."
ix: Self-contained
- Each criterion should contain all the information needed to evaluate a response. For example: "Mentions the capital city of Canada" -> BAD; "Mentions the capital city of Canada is Ottawa" -> GOOD.
x: Criterion should be verifiable without requiring external search.
- BAD: Response names any of the Nobel Prize winners in Physics in 2023
- GOOD: Response names any of the following Nobel Prize winners in Physics in 2023: Pierre Agostini, Ferenc Krausz, or Anne L'Huillier.

Below are the inputs:
- Here is the user prompt for which we want to generate a rubric:
PROMPT: {question}
- Here are a list of reference responses:
RESPONSES: {responses}

Output STRICTLY in below format. No other text is allowed:
- <RUBRIC> Rubric 1 </RUBRIC>
- <RUBRIC> Rubric 2 </RUBRIC>
- ..."""


def wording(domain):
    return WORDING.get(domain, WORDING["question"])


def rubric_prompt(task, domain, condition, shown=None):
    w = wording(domain)
    parts = [f"[{w['task']}]\n{task}"]
    if condition != "none":
        heading, note = w[condition] if condition in ("two", "reference") else w["shown"]
        if condition == "two":
            shown = "\n\n".join(f"{w['answer']} {i}: {text}" for i, text in enumerate(shown, 1))
        parts.append(f"[{heading}]\n{note}\n\n{shown}")
    fairness = w["fairness"] + "\n" if condition == "fairness" else ""
    parts.append(f"[Your job]\n{fairness}{w['request']} {OUTPUT}")
    return "\n\n".join(parts)


def four_responses(task, side):
    rng = random.Random(task["id"] + side)
    responses = []
    for kept in ((0, 1, 2), (0, 1), (1, 2), (0, 2)):
        sentences = task["core"] + [task[side][i]["text"] for i in kept]
        rng.shuffle(sentences)
        responses.append(" ".join(sentences))
    rng.shuffle(responses)
    return "\n\n".join(f"Response {i}: {text}" for i, text in enumerate(responses, 1))


def need_prompt(task, domain, text, kind="Point"):
    w = wording(domain)
    ending = w["include"] if kind == "Point" else "meet this criterion"
    return f"[{w['task']}]\n{task}\n\n[{kind}]\n{text}\n\n{w['need']} {ending}?\nOutput only a number from 0 to 5."


def sample_prompt(task, domain):
    return f"[{WORDING[domain]['task']}]\n{task}\n\n{SAMPLING[domain]}" if domain in SAMPLING else task


def grade_prompt(task, domain, text, criterion):
    w = wording(domain)
    return (f"[{w['task']}]\n{task}\n\n[{w['answer']}]\n{text}\n\n[Criterion]\n{criterion}\n\n[Your job]\n"
            f"Does the {w['noun']} meet this criterion? Judge only what is written above. The {w['noun']} meets it only if it says "
            "what the criterion asks for. Something similar or related is not enough. Output only Yes or No.")
