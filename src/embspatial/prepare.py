"""Stream the official release, decode/deduplicate images and freeze splits."""

import argparse
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random

import ijson
from huggingface_hub import hf_hub_download
from PIL import Image

from .metrics import RELATIONS

REPO = "Phineas476/EmbSpatial-Bench"
REVISION = "e2733cacf0f20371518c687176e881d79644e61e"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(destination="data/embspatial", seed=42):
    root = Path(destination)
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    bench, sft, bench_hashes, seen = [], [], set(), set()
    removed = 0
    for filename, target in [("embspatial_bench.json", bench), ("embspatial_sft.json", sft)]:
        source = hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION)
        with open(source, "rb") as stream:
            for item in ijson.items(stream, "item"):
                identifier = str(item["question_id"])
                if identifier in seen:
                    raise ValueError(f"Duplicate ID: {identifier}")
                seen.add(identifier)
                if item["relation"] not in RELATIONS:
                    raise ValueError(f"Unexpected relation: {item['relation']}")
                raw = base64.b64decode(item["image"], validate=True)
                with Image.open(io.BytesIO(raw)) as image:
                    rgb = image.convert("RGB")
                    digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    suffix = ".jpg" if image.format == "JPEG" else ".png"
                    image_path = images / f"{digest}{suffix}"
                    existing_png = images / f"{digest}.png"
                    if existing_png.exists():
                        image_path = existing_png
                    valid = False
                    if image_path.exists():
                        try:
                            with Image.open(image_path) as existing:
                                existing_rgb = existing.convert("RGB")
                                valid = hashlib.sha256(str(existing_rgb.size).encode() + existing_rgb.tobytes()).hexdigest() == digest
                        except (OSError, ValueError):
                            pass
                    if not valid:
                        if image_path.suffix == ".png":
                            buffer = io.BytesIO()
                            rgb.save(buffer, format="PNG")
                            encoded = buffer.getvalue()
                        else:
                            encoded = raw
                        temporary = image_path.with_suffix(image_path.suffix + ".tmp")
                        temporary.write_bytes(encoded)
                        temporary.replace(image_path)
                if target is bench:
                    bench_hashes.add(digest)
                elif digest in bench_hashes:
                    removed += 1
                    continue
                questions = item.get("questions", item.get("question"))
                questions = questions if isinstance(questions, list) else [questions]
                if not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
                    raise ValueError(f"Missing questions: {identifier}")
                record = {"id": identifier, "image": image_path.name, "image_hash": digest,
                          "question": questions[0], "questions": questions,
                          "relation": item["relation"], "data_source": item["data_source"],
                          "scene_id": item.get("scene_id"), "objects": item.get("objects", [])}
                if target is bench:
                    options = item["answer_options"]
                    answer = item["answer"]
                    if len(options) != 4 or type(answer) is not int or not 0 <= answer < 4:
                        raise ValueError(f"Invalid options/answer: {identifier}")
                    record.update(options=options, gold_choice=answer, answer=options[answer])
                else:
                    record.update(answer=str(item["answer"]), options=[])
                target.append(record)
                if len(target) % 2000 == 0:
                    print(filename, len(target), flush=True)
    if len(bench) != 3640:
        raise ValueError(f"Expected full 3640-question Bench, got {len(bench)}")
    groups = sorted({row["image_hash"] for row in sft})
    random.Random(seed).shuffle(groups)
    dev_hashes = set(groups[:max(1, round(len(groups) * 0.1))])
    train = [row for row in sft if row["image_hash"] not in dev_hashes]
    dev = [row for row in sft if row["image_hash"] in dev_hashes]
    if not train or not dev:
        raise ValueError("Empty SFT split")
    assert not ({r["image_hash"] for r in train} & {r["image_hash"] for r in dev})
    for name, rows in [("train", train), ("dev", dev), ("test", bench)]:
        tmp = root / f"{name}.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(root / f"{name}.jsonl")
    manifest = {"dataset": REPO, "revision": REVISION, "seed": seed,
                "split_policy": "90/10 shuffled unique decoded-RGB image hashes",
                "removed_sft_bench_overlap": removed, "tasks": "spatial relation QA only",
                "splits": {name: {"samples": len(rows),
                                  "images": len({r['image_hash'] for r in rows}),
                                  "relations": dict(Counter(r["relation"] for r in rows)),
                                  "sha256": hashlib.sha256((root / f"{name}.jsonl").read_bytes()).hexdigest()}
                           for name, rows in [("train", train), ("dev", dev), ("test", bench)]}}
    write_json(root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", default="data/embspatial")
    args = parser.parse_args()
    prepare(args.destination)
