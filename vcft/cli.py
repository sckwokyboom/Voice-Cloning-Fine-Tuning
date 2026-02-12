from __future__ import annotations

import argparse
import json
from pathlib import Path

from vcft.config import load_config
from vcft.constants import DEFAULT_CONFIG_PATH, EMOTION_PROFILES
from vcft.doctor import run_doctor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vcft", description="XTTS-v2 fine-tuning pipeline.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config.")

    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Check local environment.")
    doctor.set_defaults(handler=_cmd_doctor)

    prep = sub.add_parser("prepare-dataset", help="Prepare LJSpeech dataset with VAD+ASR.")
    prep.add_argument("--input-jsonl", default=None)
    prep.add_argument("--raw-audio-root", default=None)
    prep.add_argument("--out-dir", default=None)
    prep.add_argument("--base-model-dir", default=None)
    prep.add_argument("--project-root", default=".")
    prep.add_argument("--language", default=None)
    prep.add_argument("--disable-asr", action="store_true", help="Use source transcript instead of ASR.")
    prep.set_defaults(handler=_cmd_prepare)

    train = sub.add_parser("train-xtts", help="Run official XTTS GPT fine-tune.")
    train.add_argument("--dataset-dir", default=None)
    train.add_argument("--base-model-dir", default=None)
    train.add_argument("--out-dir", default=None)
    train.add_argument("--language", default=None)
    train.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--eval-batch-size", type=int, default=None)
    train.add_argument("--grad-accum-steps", type=int, default=None)
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--save-step", type=int, default=None)
    train.add_argument("--num-loader-workers", type=int, default=None)
    train.add_argument("--max-steps", type=int, default=None)
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--preflight-only", action="store_true")
    train.set_defaults(handler=_cmd_train)

    synth = sub.add_parser("synthesize", help="Synthesize one text file.")
    synth.add_argument("--model-dir", required=True)
    synth.add_argument("--text", required=True)
    synth.add_argument("--language", default=None)
    synth.add_argument("--emotion-profile", default=None, choices=EMOTION_PROFILES)
    synth.add_argument("--speaker-wav", default=None)
    synth.add_argument("--out-wav", required=True)
    synth.add_argument("--hard-token-limit", type=int, default=None)
    synth.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    synth.set_defaults(handler=_cmd_synthesize)

    batch = sub.add_parser("batch-synthesize", help="Synthesize texts from JSONL.")
    batch.add_argument("--model-dir", required=True)
    batch.add_argument("--phrases-jsonl", required=True)
    batch.add_argument("--out-dir", required=True)
    batch.add_argument("--language", default=None)
    batch.add_argument("--emotion-profile", default=None, choices=EMOTION_PROFILES)
    batch.add_argument("--speaker-wav", default=None)
    batch.add_argument("--hard-token-limit", type=int, default=None)
    batch.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    batch.set_defaults(handler=_cmd_batch_synthesize)

    return parser


def _cmd_doctor(args: argparse.Namespace, cfg: dict) -> int:
    report = run_doctor()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_prepare(args: argparse.Namespace, cfg: dict) -> int:
    from vcft.prepare import prepare_dataset

    paths = cfg["paths"]
    audio_cfg = cfg["audio"]
    segmentation_cfg = cfg["segmentation"]
    training_cfg = cfg["training"]
    language = args.language or training_cfg["language"]
    summary = prepare_dataset(
        input_jsonl=Path(args.input_jsonl or paths["transcripts_jsonl"]),
        raw_audio_root=Path(args.raw_audio_root or paths["raw_audio_root"]),
        out_dir=Path(args.out_dir or paths["dataset_out_dir"]),
        project_root=Path(args.project_root or paths["project_root"]).resolve(),
        base_model_dir=Path(args.base_model_dir or paths["base_model_dir"]),
        language=language,
        allowed_ext=list(audio_cfg["allowed_ext"]),
        sample_rate=int(audio_cfg["sample_rate"]),
        channels=int(audio_cfg["channels"]),
        segmentation_cfg=segmentation_cfg,
        training_cfg=training_cfg,
        disable_asr=bool(args.disable_asr),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_train(args: argparse.Namespace, cfg: dict) -> int:
    from vcft.train import train_xtts

    paths = cfg["paths"]
    training_cfg = cfg["training"]
    result = train_xtts(
        dataset_dir=Path(args.dataset_dir or paths["dataset_out_dir"]),
        base_model_dir=Path(args.base_model_dir or paths["base_model_dir"]),
        out_dir=Path(args.out_dir or paths["finetuned_model_root"]),
        language=args.language or training_cfg["language"],
        device=args.device,
        batch_size=args.batch_size or int(training_cfg["batch_size"]),
        eval_batch_size=args.eval_batch_size or int(training_cfg["eval_batch_size"]),
        grad_accum_steps=args.grad_accum_steps or int(training_cfg["grad_accum_steps"]),
        epochs=args.epochs or int(training_cfg["epochs"]),
        save_step=args.save_step or int(training_cfg["save_step"]),
        num_loader_workers=args.num_loader_workers or int(training_cfg["num_loader_workers"]),
        max_steps=args.max_steps if args.max_steps is not None else training_cfg.get("max_steps"),
        dry_run=bool(args.dry_run),
        preflight_only=bool(args.preflight_only),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    status = str(result.get("status", ""))
    return 2 if status.startswith("failed") else 0


def _cmd_synthesize(args: argparse.Namespace, cfg: dict) -> int:
    from vcft.synth import synthesize_to_file

    inference_cfg = cfg["inference"]
    training_cfg = cfg["training"]
    try:
        result = synthesize_to_file(
            model_dir=Path(args.model_dir),
            text=args.text,
            out_wav=Path(args.out_wav),
            language=args.language or inference_cfg["language"],
            emotion_profile=args.emotion_profile or inference_cfg["emotion_profile"],
            speaker_wav=Path(args.speaker_wav) if args.speaker_wav else None,
            hard_token_limit=args.hard_token_limit or int(training_cfg["hard_token_limit"]),
            device=args.device,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        error = {
            "status": "failed_synthesize",
            "error": f"{type(exc).__name__}: {exc}",
            "next_step": "Check model artifacts in --model-dir and run train with checkpoint saving enabled.",
        }
        print(json.dumps(error, indent=2, ensure_ascii=False))
        return 2


def _cmd_batch_synthesize(args: argparse.Namespace, cfg: dict) -> int:
    from vcft.synth import batch_synthesize

    inference_cfg = cfg["inference"]
    training_cfg = cfg["training"]
    try:
        summary = batch_synthesize(
            model_dir=Path(args.model_dir),
            phrases_jsonl=Path(args.phrases_jsonl),
            out_dir=Path(args.out_dir),
            language=args.language or inference_cfg["language"],
            emotion_profile=args.emotion_profile or inference_cfg["emotion_profile"],
            speaker_wav=Path(args.speaker_wav) if args.speaker_wav else None,
            hard_token_limit=args.hard_token_limit or int(training_cfg["hard_token_limit"]),
            device=args.device,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        error = {
            "status": "failed_synthesize",
            "error": f"{type(exc).__name__}: {exc}",
            "next_step": "Check model artifacts in --model-dir and run train with checkpoint saving enabled.",
        }
        print(json.dumps(error, indent=2, ensure_ascii=False))
        return 2


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return args.handler(args, cfg)
