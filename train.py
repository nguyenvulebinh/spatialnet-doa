"""Train SpatialNet-DOA with Hugging Face Trainer.

The loss is negative SI-SDR on speech rows and a silence loss on null-direction rows.
It lives on the model, so Trainer logs ``eval_loss`` only.

Usage:
    python train.py --manifests-dir data-bin/doa_synthetic/manifests --output-dir runs/spatialnet_doa
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from transformers import Trainer, TrainingArguments

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from spatialnet_doa.data import DoaDataCollator, channels_for_manifest, load_doa_dataset, prepare_batch  # noqa: E402
from spatialnet_doa.modeling_spatialnet import SpatialNetConfig, SpatialNetModel  # noqa: E402


def build_trainer(
    manifests_dir: Path,
    output_dir: Path,
    config: Optional[SpatialNetConfig] = None,
    init_from: Optional[Path] = None,
    crop_s: float = 4.0,
    per_device_train_batch_size: int = 4,
    per_device_eval_batch_size: int = 2,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 1e-3,
    warmup_steps: int = 0,
    max_steps: int = -1,
    num_train_epochs: float = 1.0,
    eval_strategy: str = "steps",
    eval_steps: int = 500,
    save_strategy: str = "steps",
    save_steps: int = 500,
    save_total_limit: Optional[int] = 10,
    logging_steps: int = 10,
    dataloader_num_workers: int = 4,
    bf16: bool = False,
    report_to: Optional[List[str]] = None,
    run_name: Optional[str] = None,
    channels: Optional[List[int]] = None,
    **training_args_kwargs,
) -> Trainer:
    """Assemble a `Trainer` ready for `.train()`.

    A plain function so a script can build a trainer for a small config without argparse.

    The encoder is sized from the manifest's `mics_m` unless `config` or `channels` is given.
    If `init_from` is set, load weights only via `from_pretrained` (fresh optimizer /
    LR schedule). Pass `warmup_steps` for linear LR warmup at the start of training.
    """
    manifest_channels = channels_for_manifest(manifests_dir)
    if init_from is not None:
        model = SpatialNetModel.from_pretrained(str(init_from))
        config = model.config
        if manifest_channels is not None and list(config.channels) != list(manifest_channels):
            raise SystemExit(
                f"checkpoint channels {list(config.channels)} do not match manifest microphones {manifest_channels}"
            )
    else:
        if config is None:
            chosen = channels if channels is not None else manifest_channels
            config = SpatialNetConfig() if chosen is None else SpatialNetConfig(channels=chosen)
        model = SpatialNetModel(config)

    dataset = load_doa_dataset(manifests_dir, sample_rate=config.sample_rate)
    train_dataset = dataset["train"].with_transform(lambda batch: prepare_batch(batch, split="train", crop_s=crop_s))
    eval_dataset = dataset["dev"].with_transform(lambda batch: prepare_batch(batch, split="dev", crop_s=crop_s))

    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        logging_steps=logging_steps,
        # Avoid `load_best_model_at_end=True`: under multi-GPU DDP it has been observed to
        # hang forever after the last eval (busy-spin on all ranks, never prints
        # train_runtime / never reaches save_model). Epoch checkpoints + trainer_state.json
        # already record `best_model_checkpoint`; we reload that explicitly after train().
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=bf16,
        dataloader_num_workers=dataloader_num_workers,
        # model has no unused params; the Trainer default True only adds autograd overhead
        # and a noisy warning under DDP.
        ddp_find_unused_parameters=False,
        # theta_deg/mixture/target aren't real "unused" columns -- they only exist after
        # `prepare_batch` runs inside the `with_transform` hook, which Trainer's column
        # pruning (based on inspecting `model.forward`'s signature against the *raw* dataset
        # columns, e.g. `mixture_path`) doesn't know about, so it must be disabled.
        remove_unused_columns=False,
        # tells Trainer's prediction_step that "target" (not the default "labels") is the
        # label tensor, so it actually computes+logs eval_loss during evaluation.
        label_names=["target"],
        # With `full_share`, later SpatialNetLayers reuse the first layer's `full` weights.
        # safetensors cannot store tied tensors under several keys, so use torch.save.
        save_safetensors=False,
        report_to=report_to if report_to is not None else [],
        run_name=run_name,
        **training_args_kwargs,
    )

    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DoaDataCollator(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifests-dir", type=Path, default=_REPO_ROOT / "data-bin" / "doa_synthetic" / "manifests")
    parser.add_argument(
        "--channels",
        type=str,
        default=None,
        help="comma-separated mixture channels to train on. Default: 0..M-1 from the manifest mics_m",
    )
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "runs" / "spatialnet_doa")
    parser.add_argument("--crop-s", type=float, default=4.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=2)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="accumulate gradients over this many micro-batches before an optimizer step "
        "(effective batch = per_device_train_batch_size * n_gpus * this)",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="linear LR warmup steps (0 = no warmup)",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="load model weights only from this checkpoint/dir (fresh optimizer + schedule)",
    )
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--eval-strategy", choices=["no", "steps", "epoch"], default="steps")
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-strategy", choices=["no", "steps", "epoch"], default="steps")
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=10,
        help="keep only the N most recent checkpoints (older ones are deleted). "
        "Pass 0 to keep all.",
    )
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--report-to",
        nargs="+",
        default=None,
        help="integrations to report metrics to (e.g. wandb). Default: none.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="experiment/run name for loggers (e.g. wandb run name)",
    )
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="skip the post-train evaluate() pass on the val (dev) split",
    )
    return parser.parse_args()


def _reload_best_checkpoint(trainer: Trainer) -> Optional[str]:
    """Load `trainer.state.best_model_checkpoint` if Trainer tracked one during eval.

    Called on every rank (DDP-safe: `Trainer._load_from_checkpoint` broadcasts weights).
    Returns the checkpoint path, or None if no eval ran / no best was recorded.
    """
    best = getattr(trainer.state, "best_model_checkpoint", None)
    if not best:
        return None
    print(f"reloading best checkpoint: {best}  (best_metric={trainer.state.best_metric})", flush=True)
    trainer._load_from_checkpoint(best)
    return best


def main() -> None:
    args = parse_args()
    trainer = build_trainer(
        manifests_dir=args.manifests_dir,
        output_dir=args.output_dir,
        init_from=args.init_from,
        crop_s=args.crop_s,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        # HF treats None as "keep all"; map CLI 0 -> None for that.
        save_total_limit=args.save_total_limit or None,
        logging_steps=args.logging_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        bf16=args.bf16,
        report_to=args.report_to,
        run_name=args.run_name,
        channels=None if args.channels is None else [int(part) for part in args.channels.split(",") if part.strip()],
    )
    print("starting trainer.train() ...", flush=True)
    trainer.train()
    print("trainer.train() finished", flush=True)

    best = _reload_best_checkpoint(trainer)
    final_dir = Path(args.output_dir) / "final"
    print(f"saving model to {final_dir} ...", flush=True)
    trainer.save_model(str(final_dir))
    print("save done", flush=True)

    if not args.skip_final_eval:
        print("running final val (dev) evaluate() ...", flush=True)
        metrics = trainer.evaluate()
        print(f"final val (dev) metrics: {metrics}", flush=True)
        if best is not None:
            print(f"(weights = best checkpoint {best})", flush=True)


if __name__ == "__main__":
    main()
