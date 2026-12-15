"""Publish a report only after all four complete Bench runs are available."""

import csv
import json
from pathlib import Path

from .metrics import calculate_metrics
from .prepare import read_jsonl, write_json

METRICS = ("F1", "P", "R", "Acc", "Acc_horizon", "Acc_depth", "Acc_vertical")


def report(root="outputs/embspatial", smoke=False):
    root = Path(root)
    rows = []
    reference_ids = None
    for model in ("blip", "llava"):
        for setting in ("zero_shot", "finetuned"):
            directory = root / f"{model}_{setting}"
            metrics = json.loads((directory / "metrics.json").read_text())
            predictions = read_jsonl(directory / "predictions.jsonl")
            ids = [row["id"] for row in predictions]
            expected_count = 8 if smoke else 3640
            if len(ids) != expected_count or len(set(ids)) != expected_count or bool(metrics.get("smoke")) != smoke:
                raise ValueError(f"Incomplete/mixed experiment: {directory}")
            if reference_ids is None:
                reference_ids = ids
            elif ids != reference_ids:
                raise ValueError("Experiments evaluated different Bench IDs")
            recomputed = calculate_metrics(predictions)
            for key in METRICS:
                if recomputed[key] != metrics[key]:
                    raise ValueError(f"Stale metrics: {directory}/{key}")
            row = {"model": model, "setting": setting,
                   **{key: metrics[key] * 100 if metrics[key] is not None else None for key in METRICS},
                   "n_samples": metrics["n_samples"], "n_invalid": metrics["n_invalid"],
                   "n_horizon": metrics["group_support"]["horizon"],
                   "n_depth": metrics["group_support"]["depth"],
                   "n_vertical": metrics["group_support"]["vertical"],
                   "best_epoch": metrics.get("best_epoch"),
                   "inference_seconds": metrics["elapsed_seconds"]}
            if setting == "finetuned":
                state = json.loads((directory / "training_state.json").read_text())
                if not state["complete"]:
                    raise ValueError("Training has not completed")
                row["epochs_completed"] = state["completed_epochs"]
                row["best_dev_accuracy"] = state["best_dev_accuracy"] * 100
                row["dev_metric"] = state.get("dev_metric", "relation_accuracy_legacy_smoke")
                row["training_seconds"] = state["history"][-1]["elapsed_seconds"]
            rows.append(row)
    write_json(root / "summary.json", {"complete": True, "smoke": smoke, "units": "percent",
               "f1_definition": "2 * macro_P * macro_R / (macro_P + macro_R); classes A/B/C/D",
               "notes": ["HF LLaVA backend instead of native llava; pad-to-square preserved",
                         "LLaVA maximum epochs changed from repo default 10 to requested 30",
                         "Dev scorer corrected for actual SFT schema: object QA for close/far; relation QA for other groups",
                         "SFT QA only; question paraphrases cycle once per epoch",
                         "No quantization; effective batch 16; patience exactly 10 non-improving epochs"],
               "results": rows})
    if (root / "external_jobs.json").exists():
        summary = json.loads((root / "summary.json").read_text())
        summary["notes"].append("User requested concurrent GPU allocation: BLIP GPU0; LLaVA GPU1, microbatch1 accumulation16, native AdamW instead of two-GPU ZeRO-2")
        write_json(root / "summary.json", summary)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/embspatial")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report(args.root, args.smoke)
