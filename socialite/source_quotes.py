"""Generate on a one-character substitution, then verify quotes against the original turns."""

import json

from socialite import signals

STRAIGHT = str.maketrans("‘’“”", "''\"\"")


def restore(result, text, previous):
    """Project a validated reading back to one untouched source spelling per span."""
    target, context = text.translate(STRAIGHT), previous.translate(STRAIGHT)
    if not result["signals"] or (target, context) == (text, previous):
        return result
    restored = []
    for item in result["signals"]:
        name = item["person"]
        if name != "speaker":
            names = {source[i:i + len(name)] for source, copy in ((text, target), (previous, context))
                     for i in signals.mentions(copy, name)}
            if len(names) != 1:
                return {"status": "abstained", "signals": []}
            name, = names
        quote = text[item["start"]:item["end"]]
        if quote.translate(STRAIGHT) != item["evidence"]:
            return {"status": "abstained", "signals": []}
        restored.append([item["kind"], name, item["basis"], quote, item["reading"]])
    return signals.parse(json.dumps(restored), text, previous)
