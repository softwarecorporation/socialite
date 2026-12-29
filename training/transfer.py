"""Out-of-domain checks using human-constructed English materials. Never used for fitting."""

import argparse
import csv
import json
from collections import defaultdict
from functools import partial
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from tokenizers import Tokenizer

from socialite import INTENTS, SARCASM_THRESHOLD, sarcasm_scores, session
from socialite.assets import CACHE, digest, download
from training.calls import binary, metrics
from training.evaluate import predict


def article_xml(article, sha256):
    path = download(f"https://pmc-oa-opendata.s3.amazonaws.com/{article}/{article}.xml",
                    CACHE / f"{article}.xml", sha256)
    return ElementTree.parse(path)


def table(article, sha256, table_id):
    rows = article_xml(article, sha256).findall(f".//table-wrap[@id='{table_id}']//tr")
    return {row[0].text: ["".join(cell.itertext()) for cell in row[1:]] for row in rows[1:]}


def irony():
    # Only the setup and target belong in the reader. Attributions like "he joked"
    # and subsequent reactions reveal an answer the listener doesn't have yet.
    def remark(line):
        setup, quote = line.split("“", 1)
        return quote.split("”", 1)[0], setup.strip()

    article = article_xml("PMC5145245.1", "62d04b2aa896b74fb0789bc3e0126e70f36986de622c5ef0f294576db425658c")
    for appendix, variants in (("A", 2), ("E", 4)):
        rows = article.findall(f".//app[@id='{appendix}']//tbody/tr")
        items = [remark("".join(row[-1].itertext())) for row in rows]
        yield f"turcan_{appendix}", [(items[i + variants], items[i]) for i in range(len(items))
                                    if i % (2 * variants) < variants]

    # Thompson et al.: punctuation held constant, with criticism and praise reversed.
    article = article_xml("PMC4999054.1", "4c7ea6fcbede84160a3309a4bc1f553d19bce584ee9d16c7feb9a84238b9ecb5")
    items = []
    for row in article.findall(".//table-wrap//tbody/tr"):
        if row[-2].text == "Full stop":
            setup, text = "".join(row[-1].itertext()).rsplit(": ", 1)
            items.append((text, setup))
    yield "ironic_criticism", list(zip(items[::4], items[3::4], strict=True))
    yield "ironic_praise", list(zip(items[2::4], items[1::4], strict=True))

    article = article_xml("PMC8660709.1", "4f9926831412fe42a79d6aa7d3b4c821260ea1b65b409a06026fba4bdb71f89a")
    lines = ["".join(p.itertext()) for p in article.findall(".//app[@id='App1']//sec/p")]
    items = [(remark(lines[i + 1])[0], lines[i]) for i in range(2, len(lines), 4)]
    yield "many", [(a, b) for a, b in zip(items[::2], items[1::2], strict=True) if a[0] == b[0]]

    # Pfeifer et al. call this field literality, but 4 means *very ironic*.
    stimuli = download("https://osf.io/download/m95s3/?revision=1", CACHE / "m95s3.csv",
                       "a603492847d3f8090bc29e0ec81846456746971efb204c1f23113dda8c02a582")
    norms = download("https://osf.io/download/tmq24/?revision=1", CACHE / "tmq24.csv",
                     "b9fa44c239fc25ecee9034f28b364a028b4aaca93f3a56462096b7de137cc721")
    with norms.open(encoding="utf-8", newline="") as f:
        ratings = {(r["item"], r["condition"]): float(r["literality0-4"]) for r in csv.DictReader(f)}
    by_reply = defaultdict(lambda: defaultdict(list))
    with stimuli.open(encoding="cp1252", newline="") as f:
        for r in csv.DictReader(f):
            for condition in ("irony", "literal"):
                setup, text = r[f"other_{condition}"].rsplit(":", 1)
                rating = ratings[r["Nr"], f"{condition}-other"]
                by_reply[text.strip()][condition].append((setup.strip(), rating))
    pairs = []
    for text, choices in by_reply.items():
        if len(choices["irony"]) == len(choices["literal"]) == 1:
            (a, high), (b, low) = choices["irony"][0], choices["literal"][0]
            if low < 2 < high:
                pairs.append(((text, a), (text, b)))
    yield "rated_irony", pairs


def humor():
    # The words alone, without the source photos. The second control is another
    # reappraisal rather than a description of the scene.
    path = download("https://pmc-oa-opendata.s3.amazonaws.com/PMC4551820.1/Table_1.DOCX",
                    CACHE / "Table_1.DOCX", "678a5bc5ade8d46c20ac6667d528e59b23eb1ec5b096983dfa7f52c5224aeeae")
    with ZipFile(path) as doc:
        table = ElementTree.fromstring(doc.read("word/document.xml")).find(".//{*}tbl")
    rows = [["".join(t.text or "" for t in c.findall(".//{*}t")).strip() for c in r.findall("{*}tc")]
            for r in table.findall("{*}tr")[2:]]
    for name, control in (("caption_description", 1), ("caption_reappraisal", 3)):
        yield name, "joke", [((r[2], ""), (r[control], "")) for r in rows]

    # Only the scripted lines in the preregistrations, never participant responses.
    def script(key, sha256):
        path = download(f"https://osf.io/download/{key}/?revision=1", CACHE / f"{key}.docx", sha256)
        with ZipFile(path) as doc:
            xml = ElementTree.fromstring(doc.read("word/document.xml"))
        return ["".join(t.text or "" for t in p.findall(".//{*}t")).strip() for p in xml.findall(".//{*}p")]

    first = script("65ce1916b74cac022683751a", "532b400786d1a3dec00d9dcf96b724f512d36fc870be98a01392289f7fcf0be1")
    second = script("65ce1915b74cac0226837519", "82d4e82f46947da2083868cbf0f2994947bb365abdd73f783c8599ab3a230343")
    third = script("nvmx4", "a6b87eb59f2905e4c4574fa6911ed9101bd0cb63a820cecb5aac87f11552ea28")
    situations = [
        (first[21].removeprefix("Scenarios"), first[22].split('"')[1], first[23].split('"')[1].rstrip('”')),
        (second[57].split(": ", 1)[1], second[59], second[60]),
        (second[79].split(": ", 1)[1], second[82].split(") ")[1].split(" [")[0], second[83]),
        (third[40].split("“")[1].strip(" ”"), third[42].split("”")[1].strip(' "'), third[41].split("“")[1].rstrip("”")),
    ]
    yield "confrontations", "joke", [((joke, setup), (direct, setup)) for setup, joke, direct in situations]


def materials():
    # Boux et al., iCO-Eval2. Set 2, negative answers. The reply stays fixed.
    path = download("https://osf.io/download/snxat/?revision=1", CACHE / "ico.csv",
                    "2d2ebf245f213b43a5634508355fb3c2fc6a4499cd4fe1c386aa045fff41acd2")
    questions = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter=";"):
            if row[0] == "2" and row[5] == "0":
                questions[row[4]][row[2]] = row[3]
    yield "refusals", "indirect", [((reply, q["indirect"]), (reply, q["direct"]))
                                    for reply, q in questions.items()]

    # Beck & Weber, Appendix. Only congruent resolutions; exclude the two items
    # dropped from the study after the recognition check.
    idioms = table("PMC7572348.1", "0512f95a1c4b220c9d5b5e09112a2f4526a81fb614c720cd8ceae8e709213ec4", "Taba")
    pairs = [((" ".join(idioms[f"{i}a"]), ""), (" ".join(idioms[f"{i}c"]), ""))
             for i in range(1, 23) if i not in (18, 19)]
    yield "idioms", "figurative", pairs
    yield "idioms_high_literality", "figurative", pairs[:11]

    # Jankowiak, English appendix. The demonstrative is itself a strong cue.
    english = table("PMC7438374.1", "cfc3e61a5209b40eac23584e3fe0427cdda75ce8d834ec546f3a9356c41c9c4f", "Tab10")
    pairs = [((metaphor, ""), (literal, "")) for metaphor, _, literal, _ in english.values()]
    yield "nominal_metaphors", "figurative", pairs
    yield "metaphors_matched_prefix", "figurative", [
        (a, b) for a, b in pairs if a[0].startswith(("This ", "These ")) == b[0].startswith(("This ", "These "))]
    for name, pairs in irony():
        if not pairs or any(a[0] != b[0] or a[1] == b[1] for a, b in pairs):
            raise ValueError(f"Mismatched irony conditions in {name}")
        yield name, "sarcasm", pairs
    yield from humor()


def evaluate(path):
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    reader = session(path)
    return measure(partial(predict, reader, tokenizer), digest(path))


def measure(classify, sha256, call=None):
    report = {"sha256": sha256}
    for name, intent, pairs in materials():
        turns = [turn for pair in pairs for turn in pair]
        labels, scores, raw = classify(turns)
        column = INTENTS.index(intent)
        difference = scores[::2, column] - scores[1::2, column]
        nonliteral = labels[::2] == column
        literal = labels[1::2] == INTENTS.index("literal")
        report[name] = {
            "pairs": len(pairs), "ranked": int((difference > 0).sum()), "ties": int((difference == 0).sum()),
            "positive": int(nonliteral.sum()), "literal": int(literal.sum()), "both": int((nonliteral & literal).sum()),
            "false_literal": int((labels[::2] == INTENTS.index("literal")).sum()),
            "abstentions": int(np.count_nonzero(labels == -1)),
        }
        if intent in ("sarcasm", "joke"):
            # Only these studies supply the two alternatives offered by the call test.
            gold = np.tile([True, False], len(pairs))
            indices = np.arange(len(turns)).reshape(-1, 2)
            report[name]["forced_intent"] = metrics(gold, binary(scores), units=indices)
            if call is not None:
                choices, _, _ = call(turns)
                report[name]["forced_call"] = metrics(gold, choices, units=indices)
        if intent == "sarcasm":
            # Tone only distinguishes sarcasm from its absence. Score both readers
            # on that binary task, separately from the stricter two-label test.
            detectors = {}
            if raw is not None:
                detectors["tone"] = sarcasm_scores(raw) >= SARCASM_THRESHOLD
            detectors["served"] = labels == column
            for key, calls in detectors.items():
                report[name][key] = {"true_positive": int(calls[::2].sum()), "false_positive": int(calls[1::2].sum()),
                                     "only_ironic_side_flagged": int((calls[::2] & ~calls[1::2]).sum())}
        if intent == "joke":
            # The study's humor condition includes sarcasm. Keep the strict score above.
            playful = np.isin(labels[::2], [column, INTENTS.index("sarcasm")])
            report[name]["joke_or_sarcasm"] = int(playful.sum())
            report[name]["either_with_literal_control"] = int((playful & literal).sum())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=CACHE / "reader.onnx")
    print(json.dumps(evaluate(parser.parse_args().reader), indent=2))
