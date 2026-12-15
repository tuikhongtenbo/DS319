"""Resumable OpenAI-client evaluation of the two fixed 500-question benchmarks.

Run from the repository root: python3 -m src.inference.inference_api_benchmarks --help
"""

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import time

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

from .inference_gemini_1_shot import ALL_EXAMPLES
from ..embspatial.metrics import calculate_metrics, normalize, parse_choice
from ..metrics.metrics import calculate_spatial_metrics

ROOT = Path(__file__).resolve().parents[2]
INSTRUCTION = (
    "You are currently a senior expert in spatial relation reasoning. "
    "Given an Image, a Question and Options, your task is to answer the correct spatial relation. "
    "Note that you only need to choose one option from all options without explaining any reason."
)
LOG = logging.getLogger(__name__)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_predictions(path):
    """Recover only an interrupted final append; reject corruption elsewhere."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records, offset = [], 0
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except (ValueError, UnicodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Corrupt prediction record in {path}") from None
            path.with_suffix(".interrupted_tail").write_bytes(line)
            with path.open("r+b") as stream:
                stream.truncate(offset)
            return records
        offset += len(line)
    if data and not data.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return records


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def freeze_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Configuration differs from {path}; use another --output-dir")
    else:
        write_json(path, value)


def encode_image(path):
    """Match the old Gemini RGB/JPEG quality=95 preprocessing."""
    with Image.open(path) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=95)
    return {"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()}}


def query_text(item):
    return (f"\nInput: Image: \nQuestion: {item['question']}, "
            f"Options: {'; '.join(item['options'])}.\nOutput:")


def build_messages(item, image_dir, example=None, example_image=None):
    """Keep the text and multimodal ordering of the old Gemini prompts."""
    if example is None:
        content = [{"type": "text", "text": INSTRUCTION + query_text(item)},
                   encode_image(image_dir / item["image"])]
    else:
        content = [
            {"type": "text", "text": INSTRUCTION +
             "\nGiven the following 1 example to learn the spatial relation reasoning task:"},
            example_image,
            {"type": "text", "text": "\n" + example["text"]},
            encode_image(image_dir / item["image"]),
            {"type": "text", "text": query_text(item)},
        ]
    return [{"role": "user", "content": content}]


def select_example(dataset, rows, train_path, image_dir, seed):
    """Use one fixed, labeled training example; exclude evaluation images."""
    excluded = {row["image"] for row in rows}
    excluded_hashes = {row.get("image_hash") for row in rows} - {None}
    if dataset == "spatialmqa":
        candidates = [dict(example, source="legacy_gemini_examples") for example in ALL_EXAMPLES
                      if example["image"] not in excluded and (image_dir / example["image"]).is_file()]
    else:
        candidates = []
    # EmbSpatial SFT has no MCQ options. Its depth QA answers name one object;
    # the actual object candidates provide options without invented distractors.
    if not candidates:
        for row in read_jsonl(train_path):
            if row["image"] in excluded or row.get("image_hash") in excluded_hashes:
                continue
            if not (image_dir / row["image"]).is_file():
                continue
            options = row.get("options") or []
            if not options and dataset == "embspatial" and row["relation"] in ("close", "far"):
                options = list(dict.fromkeys(obj["name"] for obj in row["objects"]))
            if len(options) < 2 or row["answer"] not in options:
                continue
            candidates.append({
                "id": row["id"], "image": row["image"], "source": str(train_path.resolve()),
                "text": f"Question: {row['question']}, Options: {'; '.join(options)}. Output: {row['answer']}.",
            })
    if not candidates:
        raise ValueError(f"No non-test 1-shot example image for {dataset} in {image_dir}. "
                         f"Provide training images and --{dataset}-train.")
    return random.Random(seed).choice(candidates)


def spatial_choice(output, options):
    """Resolve an unambiguous option without looking at the gold answer."""
    text = output.strip().strip("`* \t\n").rstrip(".")
    text = re.sub(r"^(?:answer|output|option|choice)(?:\s+is)?\s*:\s*", "", text, flags=re.I)
    letter = re.fullmatch(r"\(?([A-Fa-f])\)?[.)]?", text)
    if letter and ord(letter[1].upper()) - ord("A") < len(options):
        return ord(letter[1].upper()) - ord("A")
    aliases = {"left": "left of", "right": "right of", "above": "on/above",
               "on above": "on/above", "on": "on/above", "under": "below",
               "front": "in front of", "in front": "in front of"}
    normalized = normalize(text)
    normalized = normalize(aliases.get(normalized, normalized))
    hits = [i for i, option in enumerate(options) if normalize(option) == normalized]
    return hits[0] if len(hits) == 1 else None


def score_record(dataset, row, raw_output):
    predicted = (parse_choice(raw_output, row["options"]) if dataset == "embspatial"
                 else spatial_choice(raw_output, row["options"]))
    gold = row.get("gold_choice", row["options"].index(row["answer"]))
    return dict(row, raw_output=raw_output, pred_choice=predicted, gold_choice=gold,
                correct=predicted == gold, result=int(predicted == gold),
                output=row["options"][predicted] if predicted is not None else "")


def summarize(dataset, records):
    if dataset == "embspatial":
        return calculate_metrics(records)
    return dict(calculate_spatial_metrics(records), n_samples=len(records),
                n_invalid=sum(row["pred_choice"] is None for row in records))


def prepare_dataset(args, dataset):
    path = getattr(args, dataset + "_data").resolve()
    image_dir = getattr(args, dataset + "_images").resolve()
    rows = read_jsonl(path)
    if len(rows) != 500:
        raise ValueError(f"{path} has {len(rows)} rows; expected the fixed 500-sample subset")
    if len({str(row['id']) for row in rows}) != len(rows):
        raise ValueError(f"Duplicate sample IDs in {path}")
    for row in rows:
        if row["answer"] not in row["options"] or len(set(row["options"])) != len(row["options"]):
            raise ValueError(f"Invalid choices/answer: {row['id']}")
        if dataset == "embspatial" and row.get("gold_choice") != row["options"].index(row["answer"]):
            raise ValueError(f"Invalid gold_choice: {row['id']}")
    example = None
    if 1 in args.shots:
        example = select_example(dataset, rows, getattr(args, dataset + "_train"), image_dir, args.seed)
    if args.limit:
        rows = rows[:args.limit]
    required = {row["image"] for row in rows}
    if example:
        required.add(example["image"])
    missing = [name for name in sorted(required) if not (image_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{dataset}: {len(missing)} missing images in {image_dir}: {missing[:3]}")
    # Preflight every image before making any paid requests, and pin its bytes.
    checksums = {}
    for name in sorted(required):
        image_path = image_dir / name
        with Image.open(image_path) as image:
            image.verify()
        checksums[name] = hashlib.sha256(image_path.read_bytes()).hexdigest()
    return {"rows": rows, "image_dir": image_dir, "example": example,
            "provenance": {"data_path": str(path), "data_sha256": digest(rows),
                           "image_dir": str(image_dir), "images_sha256": digest(checksums)}}


def request_parameters(provider, model, messages, args):
    parameters = {"model": model, "messages": messages}
    if provider == "gpt":
        parameters.update(max_completion_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    else:
        parameters["max_tokens"] = args.max_tokens
    return parameters


def bounded_map(function, rows, workers):
    """Keep at most workers requests in flight, preserving dataset order."""
    if workers == 1:
        yield from map(function, rows)
        return
    pool = ThreadPoolExecutor(max_workers=workers)
    iterator = iter(rows)
    pending = deque()
    try:
        for _ in range(workers):
            row = next(iterator, None)
            if row is not None:
                pending.append(pool.submit(function, row))
        while pending:
            yield pending.popleft().result()
            row = next(iterator, None)
            if row is not None:
                pending.append(pool.submit(function, row))
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def run_job(args, dataset, provider, shot, prepared, client, model, base_url):
    rows, image_dir = prepared["rows"], prepared["image_dir"]
    example = prepared["example"] if shot else None
    folder = args.output_dir / dataset / f"{provider}_{shot}shot"
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=dataset, provider=provider, model=model, base_url=base_url, shot=shot,
                  sample_count=len(rows), seed=args.seed, example=example,
                  max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort if provider == "gpt" else None,
                  prompt=INSTRUCTION, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  **prepared["provenance"])
    freeze_json(folder / "config.json", config)
    freeze_json(folder / "samples.json", rows)
    predictions_path = folder / "predictions.jsonl"
    records = read_predictions(predictions_path)
    for index, record in enumerate(records):
        if index >= len(rows) or record["id"] != rows[index]["id"] or record.get("run_sha256") != digest(config):
            raise ValueError(f"Invalid resume records in {predictions_path}")
    example_image = encode_image(image_dir / example["image"]) if example else None

    def infer(row):
        messages = build_messages(row, image_dir, example, example_image)
        start = time.monotonic()
        response = client.chat.completions.create(**request_parameters(provider, model, messages, args))
        choice = response.choices[0]
        raw_output = choice.message.content or ""
        if not raw_output.strip() or choice.finish_reason != "stop":
            raise ValueError(f"Sample {row['id']}: empty/non-final completion "
                             f"(finish_reason={choice.finish_reason}); not saved as a prediction")
        record = score_record(dataset, row, raw_output)
        record.update(model_requested=model, model_returned=response.model,
                      response_id=response.id, finish_reason=choice.finish_reason,
                      usage=response.usage.model_dump() if response.usage else None,
                      latency_seconds=round(time.monotonic() - start, 3), run_sha256=digest(config))
        return record

    try:
        with predictions_path.open("a", encoding="utf-8") as output_file:
            for record in bounded_map(infer, rows[len(records):], args.workers):
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                os.fsync(output_file.fileno())
                records.append(record)
                LOG.info("%s/%s/%sshot: %s/%s", dataset, provider, shot, len(records), len(rows))
                if args.delay:
                    time.sleep(args.delay)
    finally:
        if records:
            write_json(folder / "metrics.json", {"complete": len(records) == len(rows),
                       "expected_samples": len(rows), "model": model, "shot": shot,
                       "metrics": summarize(dataset, records)})
    return {"dataset": dataset, "provider": provider, "model": model, "shot": shot,
            "complete": True, "metrics": summarize(dataset, records)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--datasets", nargs="+", choices=["embspatial", "spatialmqa"],
                        default=["embspatial", "spatialmqa"])
    parser.add_argument("--models", nargs="+", choices=["gpt", "gemini"], default=["gpt", "gemini"])
    parser.add_argument("--shots", nargs="+", type=int, choices=[0, 1], default=[0, 1])
    parser.add_argument("--gpt-model", help="Default: GPT_MODEL or gpt-5.4-nano")
    parser.add_argument("--gemini-model", help="Default: GEMINI_MODEL or legacy gemini-3.1-flash-lite")
    parser.add_argument("--gpt-base-url", help="Default: GPT_BASE_URL or https://api.openai.com/v1")
    parser.add_argument("--gemini-base-url", help="Default: GEMINI_BASE_URL or Google's OpenAI-compatible endpoint")
    parser.add_argument("--embspatial-data", type=Path, default=ROOT / "data/embspatial/test_500.jsonl")
    parser.add_argument("--embspatial-images", type=Path, default=ROOT / "data/embspatial/images")
    parser.add_argument("--embspatial-train", type=Path, default=ROOT / "data/embspatial/train.jsonl")
    parser.add_argument("--spatialmqa-data", type=Path, default=ROOT / "src/datasets/data/test_500.jsonl")
    parser.add_argument("--spatialmqa-images", type=Path, default=ROOT / "data/images/COCO2017")
    parser.add_argument("--spatialmqa-train", type=Path, default=ROOT / "src/datasets/data/train.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/api_benchmarks_500")
    parser.add_argument("--seed", type=int, default=42, help="Fixed 1-shot example selection")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high", "xhigh"], default="none")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-retries", type=int, default=3, help="SDK retries for transient API errors")
    parser.add_argument("--workers", type=int, default=1, help="Maximum concurrent requests within a job")
    parser.add_argument("--limit", type=int, help="Smoke run; use a separate --output-dir")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/images and show jobs; no API calls")
    args = parser.parse_args(argv)
    if args.limit is not None and not 1 <= args.limit <= 500:
        parser.error("--limit must be between 1 and 500")
    if args.max_tokens < 1 or args.delay < 0 or args.timeout <= 0 or args.max_retries < 0 or args.workers < 1:
        parser.error("Invalid token limit, delay, timeout or retry count")
    return args


def main(argv=None):
    args = parse_args(argv)
    load_dotenv(args.env_file, override=False)
    jobs = [(dataset, provider, shot) for dataset in dict.fromkeys(args.datasets)
            for provider in dict.fromkeys(args.models) for shot in dict.fromkeys(args.shots)
            if dataset != "spatialmqa" or provider == "gpt"]
    if not jobs:
        raise ValueError("No requested jobs: SpatialMQA is evaluated with GPT only")
    settings = {
        "gpt": (args.gpt_model or os.getenv("GPT_MODEL") or "gpt-5.4-nano",
                args.gpt_base_url or os.getenv("GPT_BASE_URL") or "https://api.openai.com/v1"),
        "gemini": (args.gemini_model or os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite",
                   args.gemini_base_url or os.getenv("GEMINI_BASE_URL") or
                   "https://generativelanguage.googleapis.com/v1beta/openai/"),
    }
    prepared = {dataset: prepare_dataset(args, dataset) for dataset in dict.fromkeys(j[0] for j in jobs)}
    plan = [{"dataset": d, "provider": p, "shot": s, "model": settings[p][0],
             "base_url": settings[p][1], "samples": len(prepared[d]["rows"])} for d, p, s in jobs]
    print(json.dumps({"jobs": plan, "total_requests": sum(j["samples"] for j in plan)}, indent=2), flush=True)
    if args.dry_run:
        return plan
    # Check all required credentials before starting any job.
    clients = {}
    for provider in dict.fromkeys(j[1] for j in jobs):
        key_name = provider.upper() + "_API_KEY"
        if not os.getenv(key_name):
            raise ValueError(f"Missing {key_name}; export it or provide --env-file")
        clients[provider] = OpenAI(api_key=os.environ[key_name], base_url=settings[provider][1],
                                  timeout=args.timeout, max_retries=args.max_retries)
    summary = []
    try:
        for dataset, provider, shot in jobs:
            summary.append(run_job(args, dataset, provider, shot, prepared[dataset], clients[provider],
                                   *settings[provider]))
            write_json(args.output_dir / "summary.json", summary)
    finally:
        for client in clients.values():
            client.close()
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        main()
    except Exception as error:
        # Avoid emitting SDK request bodies, image payloads or credentials.
        if hasattr(error, "status_code"):
            LOG.error("API request failed (%s, HTTP %s); completed predictions are saved. "
                      "Check endpoint/model/key and rerun to resume.", type(error).__name__, error.status_code)
        elif isinstance(error, (ValueError, OSError)):
            LOG.error("%s", error)
        else:
            LOG.error("%s; completed predictions are saved", type(error).__name__)
        raise SystemExit(1)
