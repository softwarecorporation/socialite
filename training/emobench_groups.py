"""Check the paper's vote totals, question grouping and failures to give a letter."""

from decimal import Decimal
import json

import numpy as np

from training import emobench as eu
from training.replay import write

# Table 1, Base, Overall EN. The paper reports all 200 targets across four orders.
PAPER = {
    "Yi-6B-Chat": "12.75", "chatglm3-6b": "20.25", "Llama-2-7b-chat-hf": "11.75",
    "Baichuan2-7B-Chat": "22.38", "Qwen-7B-Chat": "22.50", "Llama-2-13b-chat-hf": "18.12",
    "Baichuan2-13B-Chat": "26.25", "Qwen-14B-Chat": "35.50", "Baichuan2-53B": "34.88",
    "chatglm3-66b": "36.12", "gpt-3.5-turbo": "33.12", "gpt-4": "59.75",
}


if __name__ == "__main__":
    main = json.loads((eu.ROOT / "comparison.json").read_bytes())
    english, prompts, files = eu.source_rows()
    orders, exact, gold, trials = eu.archive(english, files, responses=True)
    rows = [item[:2] for item in english]
    version, data = eu.inference(rows, orders, prompts)
    if any(main[k] != v for k, v in version.items()):
        raise ValueError("Different local readings from the original comparison")
    totals = main["reconstruction"]["by_reader"]
    for name, published in PAPER.items():
        counts = totals[f"vote/{name}"]
        percent = Decimal(100 * counts["correct"]) / counts["attempts"]
        if counts["attempts"] != 800 or f"{percent:.2f}" != published:
            raise ValueError(f"Could not reproduce the paper's result for {name}")

    # No translation is shown to the reader. The first element here is only a group ID.
    source = json.loads(files["data/EU/data.json"].read_bytes())
    groups = [(item["Scenario"]["zh"], item["Subject"]["en"]) for item in source]
    by_translation = {}
    for (text, _), (translation, _) in zip(rows, groups, strict=True):
        original, group = eu.normalize(text), eu.normalize(translation)
        if by_translation.setdefault(original, group) != group:
            raise ValueError("Translation splits an English story")
    alternate = eu.compare(groups, orders, gold, trials, data, np.flatnonzero(exact), intervals=True)
    if alternate["by_reader"] != main["matched"]["by_reader"]:
        raise ValueError("New grouping changed the underlying decisions")
    report = {k: alternate[k] for k in ("targets", "scenarios", "free_gaps", "pooled_gaps", "improved")}
    report.update(english=len(by_translation), translated=len(set(by_translation.values())))

    # Retrospective diagnostic. Keep unparseable answers in every reported score.
    failures = {status: dict(attempts=0, free=0, restricted=0, fixed=0, lost=0, changed=0, at_limit=0)
                for status in ("emotion_missing", "cause_missing", "both_valid")}
    for i in np.flatnonzero(exact):
        records = data["full"][i]
        choices = eu.score.predictions([order[i] for order in orders], records)
        for record, free, restricted in zip(records, choices["free"], choices["greedy"], strict=True):
            status = "emotion_missing" if free[0] < 0 else "cause_missing" if free[1] < 0 else "both_valid"
            row = failures[status]
            row["attempts"] += 1
            row["free"] += int(free == gold[i])
            row["restricted"] += int(restricted == gold[i])
            row["fixed"] += int(free != gold[i] and restricted == gold[i])
            row["lost"] += int(free == gold[i] and restricted != gold[i])
            row["changed"] += int(free != restricted)
            row["at_limit"] += int(any(a < 0 and n == eu.LIMIT for a, n in zip(free, record["tokens"], strict=True)))
    for key, method in (("free", "free"), ("restricted", "greedy")):
        if sum(r[key] for r in failures.values()) != alternate["by_reader"][method]["correct"]:
            raise ValueError("Response audit changed a score")
    report["response_audit"] = failures
    write(eu.ROOT / "groups.json", report)
    print("Reproduced", len(PAPER), "paper scores. Groups for matched targets:",
          main["matched"]["scenarios"], "by English text,", report["scenarios"], "by translation.")
