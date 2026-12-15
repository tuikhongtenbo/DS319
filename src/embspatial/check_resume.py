"""Integration check: reload the actual ZeRO-2 checkpoint and continue backward."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from ..configs.config import ExperimentConfig
from .experiment import load_model, make_accelerator, seed_all, SFTCollator, SFTDataset
from .prepare import read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/embspatial_smoke/llava_finetuned")
    args = parser.parse_args()
    root = Path(args.root)
    state = json.loads((root / "training_state.json").read_text())
    config = ExperimentConfig.from_yaml("src/configs/embspatial_llava.yaml")
    seed_all(42)
    accelerator, _ = make_accelerator(config)
    model, processor = load_model(config, training=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, 1, 4)
    dataset = SFTDataset(read_jsonl(Path(config.dataset.data_path) / "train.jsonl")[:32])
    dataset.epoch = state["completed_epochs"]
    loader = DataLoader(dataset, batch_size=1, collate_fn=SFTCollator(processor, "llava", config.dataset.image_dir))
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    accelerator.load_state(str(root / state["resume_checkpoint"]), load_module_strict=False)
    if model.global_steps != state["global_step"]:
        raise AssertionError(f"Optimizer step mismatch: {model.global_steps} != {state['global_step']}")
    # Compare every saved trainable tensor with the reloaded model, not just output text.
    checkpoint = root / state["resume_checkpoint"] / "pytorch_model" / "mp_rank_00_model_states.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["module"]
    parameters = dict(accelerator.unwrap_model(model).named_parameters())
    checked = 0
    for name, tensor in saved.items():
        if name in parameters and parameters[name].requires_grad:
            actual = parameters[name].detach().cpu()
            if not torch.equal(actual, tensor.to(actual.dtype)):
                raise AssertionError(f"Trainable parameter differs after resume: {name}")
            checked += 1
    expected = sum(p.requires_grad for p in parameters.values())
    if checked != expected:
        raise AssertionError(f"Incomplete restored trainable tensors: {checked} != {expected}")
    model.train()
    batch = next(iter(loader))
    with accelerator.accumulate(model):
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite loss after checkpoint resume")
        accelerator.backward(loss)
    if accelerator.is_main_process:
        write_json(root / "deepspeed_resume_check.json", {"passed": True,
                   "global_step_restored": state["global_step"],
                   "trainable_tensors_restored": checked,
                   "loss_after_resume": loss.detach().item()})
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
