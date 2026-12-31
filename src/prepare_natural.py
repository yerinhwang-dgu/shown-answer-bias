import json
import re

import pyarrow.parquet as parquet
from huggingface_hub import hf_hub_download

from data import DATA, read_jsonl


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def healthbench():
    path = hf_hub_download("openai/healthbench", "2025-05-07-06-14-12_oss_eval.jsonl", repo_type="dataset")
    for row in read_jsonl(path):
        rubric = [(clean(r["criterion"]), r["points"]) for r in row["rubrics"]]
        yield row["prompt_id"], row["prompt"][0]["content"].strip(), rubric


def prbench():
    for part in ("finance", "legal"):
        path = hf_hub_download("ScaleAI/PRBench", f"data/{part}-00000-of-00001.parquet", repo_type="dataset")
        for row in parquet.read_table(path).to_pylist():
            rubric = []
            for item in row["rubric"]:
                weights = [v for k, v in item["annotations"].items() if k.endswith("_weight") and v is not None]
                rubric.append((clean(item["title"]), *weights))
            yield row["canary"].rsplit(":", 1)[1], row["prompt_0"].strip(), rubric


def main():
    ids = json.loads((DATA / "natural_ids.json").read_text(encoding="utf-8"))
    found = {key: (question, rubric) for source in (healthbench(), prbench()) for key, question, rubric in source}
    with open(DATA / "natural.jsonl", "w", encoding="utf-8") as file:
        for name, key in ids.items():
            question, rubric = found[key]
            file.write(json.dumps({"id": name, "question": question, "rubric": rubric}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
