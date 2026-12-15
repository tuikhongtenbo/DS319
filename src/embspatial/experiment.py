"""HF/Accelerate generation and training with resumable, auditable artifacts."""

import argparse
from datetime import datetime
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import (AutoProcessor, BlipForQuestionAnswering, BlipProcessor,
                          LlavaForConditionalGeneration, get_cosine_schedule_with_warmup)

from ..configs.config import ExperimentConfig
from .metrics import calculate_metrics, prediction_record, score_sft_prediction
from .prepare import read_jsonl, write_json
from .state import record_epoch

METRIC_KEYS = ("F1", "P", "R", "Acc", "Acc_horizon", "Acc_depth", "Acc_vertical")


def model_kind(config):
    return "blip" if "blip" in config.model.model_type.lower() else "llava"


def seed_all(seed=42):
    import numpy as np
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metadata(config):
    packages = {}
    for name in ("torch", "torchvision", "transformers", "accelerate", "peft", "deepspeed", "numpy", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"config": asdict(config), "packages": packages,
            "python": os.sys.executable, "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "backend": "Hugging Face Transformers; BF16; no quantization",
            "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": 20},
            "dev_selection": "SFT QA accuracy: object identity for close/far; relation for left/right/above/under",
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def load_model(config, checkpoint=None, training=False):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    kind = model_kind(config)
    name = str(checkpoint) if checkpoint and kind == "blip" else config.model.model_name_or_path
    revision = None if checkpoint and kind == "blip" else config.model.revision
    kwargs = {"revision": revision} if revision else {}
    if kind == "blip":
        processor = BlipProcessor.from_pretrained(name, **kwargs)
        model = BlipForQuestionAnswering.from_pretrained(name, **kwargs)
    else:
        processor = AutoProcessor.from_pretrained(config.model.model_name_or_path, **kwargs)
        model = LlavaForConditionalGeneration.from_pretrained(
            name, dtype=torch.bfloat16, attn_implementation="eager", **kwargs)
        # Preserve the upstream pad-to-square preprocessing rather than center-crop.
        processor.image_processor.do_center_crop = False
        processor.patch_size = model.config.vision_config.patch_size
        processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
        processor.num_additional_image_tokens = 1
        processor.tokenizer.pad_token = processor.tokenizer.unk_token
        if checkpoint:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=False)
        elif training:
            from peft import LoraConfig, get_peft_model
            targets = [name for name, module in model.named_modules()
                       if isinstance(module, torch.nn.Linear) and ".language_model." in name]
            if not targets:
                raise RuntimeError("No language-model LoRA targets found")
            if {name.rsplit(".", 1)[-1] for name in targets} != set(config.model.lora_target_modules):
                raise ValueError("Configured LoRA targets differ from the upstream all-linear language-model targets")
            model = get_peft_model(model, LoraConfig(
                r=config.model.lora_r, lora_alpha=config.model.lora_alpha,
                lora_dropout=config.model.lora_dropout, bias="none",
                target_modules=targets, modules_to_save=["multi_modal_projector"],
                task_type="CAUSAL_LM"))
            model.print_trainable_parameters()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            model.config.use_cache = False
    processor.tokenizer.padding_side = "right" if training else "left"
    return model, processor


def open_image(path, processor=None, kind="blip"):
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
    except (OSError, ValueError) as error:
        raise OSError(f"Cannot decode dataset image {path}: {error}") from error
    if kind == "llava" and image.width != image.height:
        color = tuple(int(v * 255) for v in processor.image_processor.image_mean)
        size = max(image.size)
        square = Image.new("RGB", (size, size), color)
        square.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
        image = square
    return image


def question_text(item, bench=False):
    if not bench:
        return item["question"]
    options = "\n".join(f"{letter}. {option}" for letter, option in zip("ABCD", item["options"]))
    return f"{item['question']}\n{options}\nChoose one option. Answer with its letter or exact text."


def chat(processor, question, answer=None):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)


def generate_rows(model, processor, rows, image_dir, kind, device, batch_size, bench=False):
    model.eval()
    processor.tokenizer.padding_side = "left" if kind == "llava" else "right"
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = [open_image(Path(image_dir) / row["image"], processor, kind) for row in batch]
        questions = [question_text(row, bench=bench) for row in batch]
        texts = [chat(processor, q) for q in questions] if kind == "llava" else questions
        inputs = processor(images=images, text=texts, padding=True, return_tensors="pt").to(device)
        if kind == "llava":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(**inputs, do_sample=False, num_beams=1,
                                 max_new_tokens=20, use_cache=True)
        if kind == "llava":
            ids = ids[:, inputs["input_ids"].shape[1]:]
        outputs = processor.batch_decode(ids, skip_special_tokens=True)
        for row, output in zip(batch, outputs):
            yield row, output.strip()


class SFTDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = dict(self.rows[index])
        questions = row["questions"]
        row["question"] = questions[self.epoch % len(questions)]
        return row


class SFTCollator:
    def __init__(self, processor, kind, image_dir):
        self.processor, self.kind, self.image_dir = processor, kind, Path(image_dir)

    def __call__(self, rows):
        processor = self.processor
        processor.tokenizer.padding_side = "right"
        images = [open_image(self.image_dir / row["image"], processor, self.kind) for row in rows]
        questions = [row["question"] for row in rows]
        answers = [row["answer"] for row in rows]
        if self.kind == "blip":
            inputs = processor(images=images, text=questions, padding=True, return_tensors="pt")
            targets = processor.tokenizer(answers, padding=True, return_tensors="pt")
            labels = targets["input_ids"].masked_fill(targets["attention_mask"] == 0, -100)
            # BLIP otherwise reuses labels as embedding IDs, where -100 is invalid.
            inputs["decoder_input_ids"] = targets["input_ids"]
            inputs["decoder_attention_mask"] = targets["attention_mask"]
        else:
            prefix = [chat(processor, q) for q in questions]
            texts = [chat(processor, q, a) for q, a in zip(questions, answers)]
            inputs = processor(images=images, text=texts, padding=True, return_tensors="pt")
            prefix_inputs = processor(images=images, text=prefix, padding=True, return_tensors="pt")
            labels = inputs["input_ids"].clone()
            for i, length in enumerate(prefix_inputs["attention_mask"].sum(1).tolist()):
                if not torch.equal(inputs["input_ids"][i, :length], prefix_inputs["input_ids"][i, :length]):
                    raise ValueError("Chat template prefix is not a token prefix of the training conversation")
                labels[i, :length] = -100
            labels.masked_fill_(inputs["attention_mask"] == 0, -100)
            if inputs["input_ids"].shape[1] > 2048:
                raise ValueError("SFT sequence exceeds the reference 2048-token context; refusing truncation")
        if not (labels != -100).any(1).all():
            raise ValueError("Missing supervised answer tokens")
        inputs["labels"] = labels
        return inputs


def validate_relations(model, processor, dev, config, device, rank=0, world=1):
    totals = torch.zeros(3, device=device, dtype=torch.long)
    kind = model_kind(config)
    for row, output in generate_rows(model, processor, dev[rank::world], config.dataset.image_dir,
                                     kind, device, 8 if kind == "blip" else 2):
        correct, invalid = score_sft_prediction(row, output)
        totals += torch.tensor([int(correct), 1, int(invalid)], device=device)
    if world > 1:
        torch.distributed.all_reduce(totals)
    correct, count, invalid = totals.tolist()
    if count != len(dev):
        raise RuntimeError(f"Dev coverage mismatch: {count} != {len(dev)}")
    return {"dev_accuracy": correct / count, "dev_n_samples": count, "dev_n_invalid": invalid}


def configure_paths(args, config):
    if args.jsonl_dir:
        config.dataset.data_path = args.jsonl_dir
    if args.image_dir:
        config.dataset.image_dir = args.image_dir
    if args.batch_size:
        config.training.batch_size = args.batch_size


def run_infer(args, config):
    configure_paths(args, config)
    seed_all(42)
    started = time.monotonic()
    root = Path(args.out_results or config.training.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(Path(config.dataset.data_path) / "test.jsonl")
    smoke = getattr(args, "smoke", False)
    if smoke:
        rows = rows[:8]
    elif len(rows) != 3640:
        raise ValueError("Full inference must cover all 3640 Bench questions")
    checkpoint = Path(args.out_checkpoint) if args.out_checkpoint else None
    if checkpoint and (checkpoint / "best_model").is_dir():
        checkpoint = checkpoint / "best_model"
    if checkpoint and not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    meta = metadata(config)
    meta.update(checkpoint=str(checkpoint) if checkpoint else None, smoke=smoke,
                dataset_manifest=json.loads((Path(config.dataset.data_path) / "manifest.json").read_text()))
    kind = model_kind(config)
    predictions = []
    prediction_path = root / "predictions.jsonl"
    # Resume only predictions produced by exactly the same run configuration.
    fingerprint = hashlib.sha256(json.dumps({"config": asdict(config), "checkpoint": str(checkpoint),
                    "checkpoint_training_state": json.loads((checkpoint.parent / "training_state.json").read_text())
                        if checkpoint and (checkpoint.parent / "training_state.json").exists() else None,
                    "smoke": smoke, "test_hash": meta["dataset_manifest"]["splits"]["test"]["sha256"]}, sort_keys=True).encode()).hexdigest()
    fingerprint_path = root / "prediction_fingerprint.json"
    if prediction_path.exists():
        if not fingerprint_path.exists() or json.loads(fingerprint_path.read_text())["sha256"] != fingerprint:
            raise RuntimeError("Existing predictions have a different configuration")
        predictions = read_jsonl(prediction_path)
        if [p["id"] for p in predictions] != [r["id"] for r in rows[:len(predictions)]]:
            raise ValueError("Cannot resume predictions with mismatched IDs/order")
    if len(predictions) == len(rows) and (root / "metrics.json").exists():
        metrics = json.loads((root / "metrics.json").read_text())
        recomputed = calculate_metrics(predictions)
        if all(metrics[key] == recomputed[key] for key in METRIC_KEYS):
            print("Complete, verified inference already exists:", root, flush=True)
            return metrics
    previous_elapsed = 0.0
    if prediction_path.exists() and (root / "resolved_config.json").exists():
        old_meta = json.loads((root / "resolved_config.json").read_text())
        old_start = datetime.fromisoformat(old_meta["started_at_utc"].replace("Z", "+00:00")).timestamp()
        previous_elapsed = old_meta.get("prior_elapsed_seconds", 0.0) + max(0.0, prediction_path.stat().st_mtime - old_start)
    meta["prior_elapsed_seconds"] = previous_elapsed
    write_json(root / "resolved_config.json", meta)
    model, processor = load_model(config, checkpoint)
    model.to("cuda")
    if checkpoint and smoke:
        reference = json.loads((checkpoint / "reload_reference.json").read_text())
        dev = read_jsonl(Path(config.dataset.data_path) / "dev.jsonl")[:2]
        actual = [{"id": row["id"], "output": output} for row, output in generate_rows(
            model, processor, dev, config.dataset.image_dir, kind, torch.device("cuda"), 1)]
        if actual != reference:
            raise AssertionError(f"Checkpoint reload changed greedy predictions: {actual} != {reference}")
        write_json(root / "checkpoint_reload_check.json", {"passed": True, "predictions": actual})
    write_json(fingerprint_path, {"sha256": fingerprint})
    remaining = rows[len(predictions):]
    with prediction_path.open("a", encoding="utf-8") as stream:
        iterator = generate_rows(model, processor, remaining, config.dataset.image_dir, kind,
                                 torch.device("cuda"), 16 if kind == "blip" else 4, bench=True)
        for row, output in tqdm(iterator, total=len(remaining), desc=f"{kind} Bench"):
            record = prediction_record(row, output)
            predictions.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
    if len(predictions) != len(rows) or len({r['id'] for r in predictions}) != len(rows):
        raise ValueError("Incomplete or duplicated predictions")
    metrics = calculate_metrics(predictions)
    metrics.update(elapsed_seconds=previous_elapsed + time.monotonic() - started, smoke=smoke,
                   model=kind, setting="finetuned" if checkpoint else "zero_shot")
    if checkpoint:
        state = checkpoint.parent / "training_state.json"
        if state.exists():
            metrics["best_epoch"] = json.loads(state.read_text())["best_epoch"]
    write_json(root / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def make_accelerator(config):
    from accelerate import Accelerator, DeepSpeedPlugin
    cfg = config.training
    plugin = None
    if cfg.deepspeed_zero_stage:
        plugin = DeepSpeedPlugin(zero_stage=cfg.deepspeed_zero_stage,
                                gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                                gradient_clipping=cfg.max_grad_norm)
        plugin.deepspeed_config["zero_optimization"].update(
            reduce_bucket_size=16777216, allgather_bucket_size=16777216,
            overlap_comm=False, contiguous_gradients=True)
    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                              deepspeed_plugin=plugin, step_scheduler_with_optimizer=False)
    return accelerator, plugin


def run_train(args, config):
    configure_paths(args, config)
    seed_all(config.training.seed)
    cfg = config.training
    kind = model_kind(config)
    smoke = getattr(args, "smoke", False)
    accelerator, plugin = make_accelerator(config)
    root = Path(args.out_checkpoint or cfg.output_dir)
    results = Path(args.out_results or root)
    results.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    train = read_jsonl(Path(config.dataset.data_path) / "train.jsonl")
    dev = read_jsonl(Path(config.dataset.data_path) / "dev.jsonl")
    if smoke:
        train, dev = train[:32], dev[:8]
    effective_batch = cfg.batch_size * cfg.gradient_accumulation_steps * accelerator.num_processes
    if effective_batch != 16:
        raise ValueError(f"Expected effective batch 16, got {effective_batch}")
    model, processor = load_model(config, training=True)
    if kind == "llava":
        for name, parameter in model.named_parameters():
            expected = "lora_" in name or ".modules_to_save." in name
            if parameter.requires_grad != expected:
                raise RuntimeError(f"Unexpected trainability: {name}")
    dataset = SFTDataset(train)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0,
                        collate_fn=SFTCollator(processor, kind, config.dataset.image_dir))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate,
                                 weight_decay=0.01 if kind == "blip" else cfg.weight_decay)
    epochs = 2 if smoke else cfg.num_epochs
    steps_per_epoch = math.ceil(len(loader) / accelerator.num_processes / cfg.gradient_accumulation_steps)
    if kind == "blip":
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    else:
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=math.ceil(steps_per_epoch * epochs * cfg.warmup_ratio),
            num_training_steps=steps_per_epoch * epochs)
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    state = {"completed_epochs": 0, "best_dev_accuracy": -1.0, "best_epoch": None,
             "bad_epochs": 0, "global_step": 0, "effective_batch": effective_batch,
             "dev_metric": "sft_qa_accuracy_v1",
             "history": [], "smoke": smoke, "complete": False}
    state_path = root / "training_state.json"
    run_fingerprint = hashlib.sha256(json.dumps({"config": asdict(config), "smoke": smoke,
        "manifest": json.loads((Path(config.dataset.data_path) / "manifest.json").read_text())},
        sort_keys=True).encode()).hexdigest()
    state["run_fingerprint"] = run_fingerprint
    if getattr(args, "resume", False) and state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Training configuration or dataset changed since checkpoint")
        if state["smoke"] != smoke or state["effective_batch"] != effective_batch:
            raise ValueError("Resume configuration mismatch")
        if state["complete"]:
            accelerator.print("Training already complete")
            return state
        if state.get("dev_metric") != "sft_qa_accuracy_v1":
            raise ValueError("Cannot resume incomplete training with a different dev scorer")
        accelerator.load_state(str(root / state["resume_checkpoint"]),
                               **({"load_module_strict": False} if plugin else {}))
    if accelerator.is_main_process:
        meta = metadata(config)
        meta.update(world_size=accelerator.num_processes, effective_batch=effective_batch, smoke=smoke,
                    trainable_parameters=sum(p.numel() for p in parameters),
                    resume_checkpoint_excludes_frozen_base=bool(plugin),
                    dataset_manifest=json.loads((Path(config.dataset.data_path) / "manifest.json").read_text()))
        if plugin:
            meta["deepspeed_config"] = {key: value for key, value in plugin.deepspeed_config.items()
                                         if key != "steps_per_print"}
        write_json(results / "resolved_config.json", meta)
        processor.save_pretrained(results / "processor")
    accelerator.wait_for_everyone()
    started = time.monotonic()
    previous_seconds = state["history"][-1]["elapsed_seconds"] if state["history"] else 0
    for epoch in range(state["completed_epochs"], epochs):
        dataset.epoch = epoch
        model.train()
        processor.tokenizer.padding_side = "right"
        losses = torch.zeros(2, device=accelerator.device, dtype=torch.float64)
        for batch in tqdm(loader, desc=f"{kind} epoch {epoch + 1}/{epochs}", disable=not accelerator.is_main_process):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                accelerator.backward(loss)
                if accelerator.sync_gradients and cfg.max_grad_norm > 0 and not plugin:
                    accelerator.clip_grad_norm_(parameters, cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                if accelerator.sync_gradients:
                    if kind == "llava":
                        scheduler.step()
                    state["global_step"] += 1
                losses += torch.tensor([loss.detach().double(), 1], device=accelerator.device)
                if accelerator.is_main_process and accelerator.sync_gradients and state["global_step"] % 50 == 0:
                    write_json(results / "progress.json", {"epoch": epoch + 1,
                               "global_step": state["global_step"], "loss": loss.detach().item(),
                               "effective_batch": effective_batch,
                               "elapsed_seconds": previous_seconds + time.monotonic() - started})
        losses = accelerator.reduce(losses, reduction="sum")
        bare = accelerator.unwrap_model(model)
        metric = validate_relations(bare, processor, dev, config, accelerator.device,
                                    accelerator.process_index, accelerator.num_processes)
        metric.update(epoch=epoch + 1, train_loss=(losses[0] / losses[1]).item(),
                      learning_rate=optimizer.param_groups[0]["lr"],
                      elapsed_seconds=previous_seconds + time.monotonic() - started)
        if kind == "blip":
            scheduler.step()
        improved = record_epoch(state, metric, epochs, cfg.patience)
        if improved:
            if accelerator.is_main_process:
                bare.save_pretrained(root / "best_model", safe_serialization=True)
                processor.save_pretrained(root / "best_model")
                if smoke:
                    reference = [{"id": row["id"], "output": output} for row, output in generate_rows(
                        bare, processor, dev[:2], config.dataset.image_dir, kind, accelerator.device, 1)]
                    write_json(root / "best_model" / "reload_reference.json", reference)
        accelerator.wait_for_everyone()
        previous_checkpoint = state.get("resume_checkpoint")
        state["resume_checkpoint"] = f"state_epoch_{epoch + 1:03d}"
        accelerator.save_state(str(root / state["resume_checkpoint"]),
                               **({"exclude_frozen_parameters": True} if plugin else {}))
        if accelerator.is_main_process:
            write_json(state_path, state)
            write_json(results / "history.json", state["history"])
            print(json.dumps(metric), flush=True)
            # The previous committed checkpoint survives until the new state is durable.
            if previous_checkpoint and previous_checkpoint != state["resume_checkpoint"]:
                shutil.rmtree(root / previous_checkpoint)
        accelerator.wait_for_everyone()
        if state["complete"]:
            break
        if smoke and getattr(args, "smoke_stop_after", None) == epoch + 1:
            break
    accelerator.end_training()
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["train", "infer"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out_results")
    parser.add_argument("--out_checkpoint")
    parser.add_argument("--jsonl_dir")
    parser.add_argument("--image_dir")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-stop-after", type=int, help="Test restart after a committed smoke epoch")
    args = parser.parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    (run_train if args.mode == "train" else run_infer)(args, config)


if __name__ == "__main__":
    main()
