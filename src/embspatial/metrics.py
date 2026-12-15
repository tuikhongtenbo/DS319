"""Ground-truth-independent answer parsing and explicitly defined metrics."""

import re
import unicodedata

RELATIONS = ("left", "right", "close", "far", "above", "under")
AXES = {"horizon": ("left", "right"), "depth": ("close", "far"),
        "vertical": ("above", "under")}


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


PARSER_VERSION = "choice_semantic_v2"


def canonical_choice(text):
    """Normalize common spatial paraphrases without dropping entity names/order."""
    text = normalize(text)
    replacements = (
        (r"\b(?:on top of|higher than|higher up than|over)\b", "above"),
        (r"\b(?:underneath|beneath|below|lower than)\b", "under"),
        (r"\b(?:at the left side of|on the left side of|to the left of|on the left of|left of)\b", "left"),
        (r"\b(?:at the right side of|on the right side of|to the right of|on the right of|right of)\b", "right"),
        (r"\b(?:closest|closer|nearest|nearer|near|close to)\b", "close"),
        (r"\b(?:farthest|furthest|farther|further|far away from)\b", "far"),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    return " ".join(word for word in text.split() if word not in {"a", "an", "the", "is", "are"})


def parse_choice(output, options):
    """Flexible option matching, with no access to the gold or question relation.

    Resolve positive answer evidence only. Refuse ties, contradictory evidence,
    unsupported yes/no and numbers, rather than guessing the closest option.
    """
    if len(options) != 4:
        raise ValueError("EmbSpatial evaluation requires exactly four options")
    raw = unicodedata.normalize("NFKC", str(output or "")).strip()
    if not raw:
        return None
    # Exclude explicitly rejected alternatives, e.g. 'B, not A'. A complex
    # negated explanation remains unsupported rather than reversing its meaning.
    rejection = re.search(r"\b(?:not|neither|nor|isn.t|aren.t)\b", raw, re.I)
    if rejection and not re.search(r"(?:[,;]|\bbut)\s*$", raw[:rejection.start()]):
        return None
    positive = raw[:rejection.start()] if rejection else raw
    positive = re.sub(r"\bbut\s*$", "", positive, flags=re.I).strip(" ,;.-")
    text = normalize(positive)
    if not text or re.search(r"\b(?:maybe|perhaps|either|unsure|uncertain)\b", text):
        return None
    letters = set()
    if re.fullmatch(r"[\s\(\[]*([A-Da-d])[\s\)\].!:]*", positive):
        letters.add(ord(positive.strip(" \t\n()[] .!:").upper()) - ord("A"))
    pattern = r"\b(?:answer|option|choice|choose|select|pick|selected|choose option|select option|pick option)(?:\s+is)?\s*[:=\-]?\s*\(?([A-Da-d])\)?(?=\s*(?:[.,;:!]|$))"
    for match in re.finditer(pattern, positive, re.I):
        letters.add(ord(match[1].upper()) - ord("A"))
    match = re.match(r"^\s*([A-Da-d])[.)]\s+", positive)
    if match:
        letters.add(ord(match[1].upper()) - ord("A"))
    if re.search(r"\b[A-D]\)?\s*(?:or|and|/|,)\s*\(?[A-D]\b", positive, re.I):
        return None
    normalized = [normalize(option) for option in options]
    # Exact matches take precedence over nested names, e.g. toilet paper/toilet.
    hits = {i for i, option in enumerate(normalized) if text == option}
    if not hits:
        hits = {i for i, option in enumerate(normalized) if option and f" {option} " in f" {text} "}
        hits = {i for i in hits if not any(i != j and normalized[i] != normalized[j]
                and f" {normalized[i]} " in f" {normalized[j]} " for j in hits)}
    if not hits:
        content = re.sub(r"^\s*[A-D][.)]\s+", "", positive, flags=re.I)
        canonical = canonical_choice(content)
        candidates = [canonical_choice(option) for option in options]
        hits = {i for i, candidate in enumerate(candidates)
                if candidate and (canonical == candidate or f" {candidate} " in f" {canonical} ")}
        # Relation-only answers may identify an option, but never infer object
        # identity from a depth relation or invert a generated full sentence.
        relation = parse_relation(content)
        bare_relation = canonical in {"left", "right", "above", "under", "close", "far"}
        if not hits and relation and bare_relation:
            hits = {i for i, option in enumerate(options) if parse_relation(option) == relation}
    candidates = letters | hits
    return next(iter(candidates)) if len(candidates) == 1 else None


def parse_relation(output):
    """Extract a unique generated relation; ambiguity/negation is invalid."""
    text = normalize(output)
    if re.search(r"\b(?:not|neither|nor|isn t|aren t)\b", text):
        return None
    patterns = {
        "left": r"\bleft\b", "right": r"\bright\b",
        "above": r"\b(?:above|over|higher|on top of)\b",
        "under": r"\b(?:under|underneath|below|beneath|lower)\b",
        "close": r"\b(?:close|closer|closest|near|nearer|nearest|shortest distance)\b",
        "far": r"\b(?:far|farther|farthest|further|furthest|longest distance)\b",
    }
    hits = [relation for relation, pattern in patterns.items() if re.search(pattern, text)]
    return hits[0] if len(hits) == 1 else None


def prediction_record(item, output):
    predicted = parse_choice(output, item["options"])
    return {key: item[key] for key in
            ("id", "image", "question", "options", "answer", "gold_choice", "relation", "data_source")} | {
        "raw_output": output, "pred_choice": predicted,
        "correct": predicted == item["gold_choice"],
    }


def score_sft_prediction(item, output):
    """Depth QA answers name objects; directional QA answers describe relations.

    Candidate extraction is independent of the gold answer. The relation field
    selects the task's output type, not the predicted object or answer.
    """
    if item["relation"] in ("close", "far"):
        text = normalize(output)
        names = {normalize(obj["name"]) for obj in item["objects"]}
        hits = {name for name in names if name and f" {name} " in f" {text} "}
        if text in names:
            hits = {text}
        else:
            # 'toilet paper' is one object, even if another candidate is 'toilet'.
            hits = {name for name in hits if not any(name != other and
                    f" {name} " in f" {other} " for other in hits)}
        if re.search(r"\b(?:not|neither|nor)\b", text):
            hits = set()
        predicted = next(iter(hits)) if len(hits) == 1 else None
        return predicted == normalize(item["answer"]), predicted is None
    predicted = parse_relation(output)
    return predicted == item["relation"], predicted is None


def calculate_metrics(records):
    if not records:
        raise ValueError("Cannot report metrics for an empty evaluation")
    tp, predicted, gold = [0] * 4, [0] * 4, [0] * 4
    support = {axis: 0 for axis in AXES}
    correct_axis = dict.fromkeys(AXES, 0)
    correct = invalid = 0
    for row in records:
        y = row["gold_choice"]
        if type(y) is not int or not 0 <= y < 4 or row["relation"] not in RELATIONS:
            raise ValueError(f"Invalid evaluation record: {row.get('id')}")
        # Always recompute from raw generation; never trust a stored result flag.
        p = parse_choice(row["raw_output"], row["options"])
        gold[y] += 1
        if p is None:
            invalid += 1
        else:
            predicted[p] += 1
        hit = p == y
        if hit:
            correct += 1
            tp[y] += 1
        for axis, relations in AXES.items():
            if row["relation"] in relations:
                support[axis] += 1
                correct_axis[axis] += int(hit)
    precision = sum(t / p if p else 0 for t, p in zip(tp, predicted)) / 4
    recall = sum(t / g if g else 0 for t, g in zip(tp, gold)) / 4
    return {"P": precision, "R": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "Acc": correct / len(records),
            **{f"Acc_{axis}": correct_axis[axis] / n if n else None for axis, n in support.items()},
            "n_samples": len(records), "n_correct": correct, "n_invalid": invalid,
            "group_support": support,
            "class_counts": {"tp": tp, "predicted": predicted, "gold": gold},
            "parser_version": PARSER_VERSION,
            "f1_definition": "harmonic mean of macro P and macro R over A/B/C/D"}
