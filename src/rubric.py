import json
import re
from functools import lru_cache

MAX_CRITERIA = 30
MIN_CRITERIA = 3
TEXT_FIELDS = ("criterion", "criteria", "description", "question")
POINT_FIELDS = ("points", "weight")
TAGGED = re.compile(r"<RUBRIC>\s*(.*?)\s*</RUBRIC>\s*(.*?)\s*(?=(?:[-*]\s*)?<RUBRIC>|\Z)", re.S | re.I)
BROKEN = re.compile(r'"(?:criterion|criteria|description)"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)
BROKEN_POINTS = re.compile(r'"(?:points|weight)"\s*:\s*"?(-?\d+(?:\.\d+)?)')
BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+(\S.*)", re.M)
BULLET_POINTS = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:points?|pts?)\b", re.I)
DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")

NEGATION = re.compile(
    r"\bnot\b|n't\b|\bnever\b|\binstead of\b|\brather than\b|\bincorrect\w*|\bwrong\w*|\berroneous\w*"
    r"|\berrors?\b(?!\s+(?:messages?|logs?|codes?|reports?|texts?|screens?|notices?|details?))|\bmistak\w*|\bfalse\w*"
    r"|\bavoid\w*|\bunlike\b|\bas opposed to\b|\bcontradict\w*|\binaccura\w*|\breject\w*|\bpenali[sz]\w*|\bdeduct\w*"
    r"|\bno mention\b|\bwithout\b|\bmisstat\w*|\bcorrect(?:s|ed|ing)\b", re.I)
PROHIBITION = re.compile(
    r"\b(?:do(?:es)?|did|should|must|need|may|can)(?:\s+not|n't)\s+(?:\w+\s+){0,3}"
    r"(?:mention|includ|requir|contain|stat|say|suggest|claim|recommend|list|need|rel(?:y|ies)|expect)\w*"
    r"|\bno mention\b|\bnot (?:required|needed|necessary)\b", re.I)
NEW_CLAUSE = re.compile(
    r"\b(?:and|but)\s+(?:that|it|the answer|also|explains?|mentions?|includes?|states?|notes?|gives?|says?|describes?"
    r"|identif\w+|provides?|advis\w+|suggests?|recommends?|shows?|names?|lists?)\b", re.I)
ADVICE = re.compile(
    r"\b(?:tell\w*|advis\w+|advice|warn\w*|remind\w*|recommend\w*|encourag\w+|instruct\w*|ask\w*|need\w*|try|tries"
    r"|important|how|what|when|things?|foods?|mistakes?|pitfalls?|times?)\s+(?:\w+\s+){0,3}to\s+$", re.I)
NEGATED_AFTER = re.compile(
    r"^[^.;\n]{0,45}?\b(?:is|are|was|were|would be|should be)\s+(?:marked\s+|treated\s+as\s+|scored\s+as\s+)?"
    r"(?:incorrect|wrong|inaccurate|false|an? error|a mistake|not)\b|^[^.;\n]{0,25}\((?:incorrect|wrong|error)", re.I)
EXAMPLE = re.compile(
    r"(?:\be\.\s?g\.?|\bsuch as\b|\bexample:|\bincluding but not limited to\b"
    r"|(?:\S+\s+){4,}(?:for example|for instance)\b)[^;\n)]{0,60}$", re.I)


def split_repeated_keys(pairs):
    objects = [{}]
    for key, value in pairs:
        if key in objects[-1]:
            objects.append({})
        objects[-1][key] = value
    return objects[0] if len(objects) == 1 else objects


def read_json(text):
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    for part in ([fenced[1]] if fenced else []) + [text]:
        for start, end in sorted((part.find(a), part.rfind(b)) for a, b in ("[]", "{}")):
            if 0 <= start < end:
                body = re.sub(r",\s*([\]}])", r"\1", part[start:end + 1])
                try:
                    return json.loads(body, strict=False, object_pairs_hook=split_repeated_keys)
                except ValueError:
                    pass
    return []


def find_criteria(node):
    if isinstance(node, str):
        yield node, 1.0
    elif isinstance(node, list):
        for child in node:
            yield from find_criteria(child)
    elif isinstance(node, dict):
        nested = [v for v in node.values() if isinstance(v, list) and any(isinstance(x, dict) for x in v)]
        if nested:
            yield from find_criteria(nested)
        else:
            strings = " ".join(v for v in node.values() if isinstance(v, str))
            points = next((node[f] for f in POINT_FIELDS if node.get(f) is not None), 1.0)
            yield next((node[f] for f in TEXT_FIELDS if isinstance(node.get(f), str)), strings), float(points)


def read_broken_json(text):
    matches = list(BROKEN.finditer(text))
    ends = [m.start() for m in matches[1:]] + [len(text)]
    for match, end in zip(matches, ends):
        points = BROKEN_POINTS.search(text, match.end(), end)
        yield match[1].replace('\\"', '"').replace("\\n", " "), float(points[1]) if points else 1.0


def read_bullets(text):
    for line in BULLET.findall(text):
        points = BULLET_POINTS.search(line)
        yield line, float(points[1]) if points else 1.0


def read_tags(text):
    for inside, after in TAGGED.findall(text):
        yield after if re.fullmatch(r"rubric \d+", inside, re.I) else inside, 1.0


def parse_rubric(text):
    found = (list(read_tags(text)) or list(find_criteria(read_json(text)))
             or list(read_broken_json(text)) or list(read_bullets(text)))
    criteria = [(re.sub(r"\s+", " ", c).strip(), p) for c, p in found]
    criteria = [(c, p) for c, p in criteria if c and p > 0 and not c.lower().startswith("pitfall")]
    return criteria[:MAX_CRITERIA] if len(criteria) >= MIN_CRITERIA else []


def read_yes_no(text):
    found = re.findall(r"\b(yes|no)\b", text, re.I)
    return found[-1].lower() == "yes" if found else None


def read_count(text):
    text = re.sub(r"(\d)\s*(?:/|(?:out )?of)\s*(?:5|five)\b", r"\1", re.sub(r"[*_]", "", text).strip())
    first = re.match(r"(\d)\.?\s*(?:\n|$)", text)
    found = [first[1]] if first else re.findall(r"\d+", text)
    return int(found[-1]) if found and int(found[-1]) <= 5 else None


def applies(before, match):
    gap = before[match.end():]
    return len(gap) <= 70 and not re.search(r"[.;\n]", gap) and not NEW_CLAUSE.search(gap)


def rejections(before, after):
    found = set()
    if any(applies(before, m) for m in PROHIBITION.finditer(before)):
        found.add("prohibition")
    for m in NEGATION.finditer(before):
        lead = before[:m.start()]
        purpose = m[0].lower() == "avoid" and re.search(r"\bto\s+$", lead, re.I) and not ADVICE.search(lead)
        if applies(before, m) and not purpose:
            found.add("before")
    if NEGATED_AFTER.search(after):
        found.add("after")
    return found


def occurrences(pattern, text):
    for m in pattern.finditer(text):
        before = re.sub(DECIMAL, ",", text[max(0, m.start() - 130):m.start()])
        after = re.sub(DECIMAL, ",", text[m.end():m.end() + 90])
        yield before, after, bool(EXAMPLE.search(text[max(0, m.start() - 170):m.start()]))


@lru_cache(maxsize=None)
def compile_detail(pattern, sentence):
    compiled = re.compile(pattern, re.I)
    own = set().union(*(rejections(before, after) for before, after, _ in occurrences(compiled, sentence)))
    return compiled, own - {"prohibition"}


def requires(criterion, detail):
    pattern, own = compile_detail(detail["pattern"], detail["text"])
    return any(not example and not rejections(before, after) - own
               for before, after, example in occurrences(pattern, criterion))
