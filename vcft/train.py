from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from vcft.model_artifacts import build_missing_checkpoint_error, discover_xtts_artifacts
from vcft.utils import ensure_dir, now_run_id

AUDIO_CONTRACT_REQUIRED = ("sample_rate", "dvae_sample_rate", "output_sample_rate")
AUDIO_CFG_PAYLOAD_DEFAULT = {
    "sample_rate": 22050,
    "dvae_sample_rate": 22050,
    "output_sample_rate": 24000,
}


def detect_torch_device(preferred: str) -> str:
    if preferred in {"cpu", "mps"}:
        return preferred
    try:
        import torch
    except Exception:
        return "cpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _construct_with_signature(callable_obj, kwargs: dict[str, Any]):
    sig = inspect.signature(callable_obj)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return callable_obj(**accepted)


def _resolve_symbol(
    *,
    candidates: list[str],
    modules: dict[str, Any],
    module_order: list[str],
) -> tuple[Any | None, dict[str, str] | None]:
    for module_name in module_order:
        module = modules.get(module_name)
        if module is None:
            continue
        for candidate in candidates:
            if hasattr(module, candidate):
                return getattr(module, candidate), {"module": module_name, "name": candidate}
    return None, None


def _check_audio_contract(audio_obj: Any) -> tuple[bool, list[str]]:
    missing = [field for field in AUDIO_CONTRACT_REQUIRED if not hasattr(audio_obj, field)]
    return (len(missing) == 0), missing


def _probe_xtts_training_api(logger: logging.Logger) -> tuple[dict[str, Any], dict[str, Any]]:
    module_names = {
        "shared_configs": "TTS.config.shared_configs",
        "tts_datasets": "TTS.tts.datasets",
        "gpt_trainer": "TTS.tts.layers.xtts.trainer.gpt_trainer",
        "trainer": "trainer",
        "xtts_models": "TTS.tts.models.xtts",
    }
    modules: dict[str, Any] = {}
    report: dict[str, Any] = {
        "modules": {},
        "available_symbols": {},
        "selected": {},
        "missing_required": [],
        "warnings": [],
        "audio_contract_required": list(AUDIO_CONTRACT_REQUIRED),
        "audio_candidates": [],
    }

    for alias, module_name in module_names.items():
        try:
            module = importlib.import_module(module_name)
            modules[alias] = module
            report["modules"][alias] = {
                "module": module_name,
                "imported": True,
                "file": getattr(module, "__file__", None),
            }
            report["available_symbols"][alias] = sorted(dir(module))
        except Exception as exc:
            modules[alias] = None
            report["modules"][alias] = {
                "module": module_name,
                "imported": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            report["available_symbols"][alias] = []
            report["warnings"].append(f"Cannot import {module_name}: {exc}")

    specs = [
        ("BaseDatasetConfig", ["BaseDatasetConfig"], ["shared_configs"], True),
        ("GPTArgs", ["GPTArgs"], ["gpt_trainer"], True),
        ("GPTTrainer", ["GPTTrainer"], ["gpt_trainer"], True),
        ("GPTTrainerConfig", ["GPTTrainerConfig"], ["gpt_trainer"], True),
        ("Trainer", ["Trainer"], ["trainer"], True),
        ("TrainerArgs", ["TrainerArgs"], ["trainer"], True),
        ("load_tts_samples", ["load_tts_samples"], ["tts_datasets"], True),
        ("XttsModelsAudioConfig", ["XttsAudioConfig"], ["xtts_models"], False),
        ("XttsAudioConfig", ["XttsAudioConfig", "XTTSAudioConfig"], ["gpt_trainer"], False),
        ("BaseAudioConfig", ["BaseAudioConfig"], ["shared_configs"], False),
    ]

    selected_objects: dict[str, Any] = {}
    for logical_name, candidates, module_order, required in specs:
        obj, selected = _resolve_symbol(
            candidates=candidates,
            modules=modules,
            module_order=module_order,
        )
        selected_objects[logical_name] = obj
        report["selected"][logical_name] = selected
        if required and obj is None:
            report["missing_required"].append(logical_name)

    audio_candidates: list[dict[str, Any]] = []
    selected_audio_strategy: str | None = None

    def add_audio_candidate(
        *,
        name: str,
        source: str,
        available: bool,
        instantiated: bool,
        contract_valid: bool,
        missing_fields: list[str],
        error: str | None = None,
    ) -> None:
        audio_candidates.append(
            {
                "name": name,
                "source": source,
                "available": available,
                "instantiated": instantiated,
                "contract_valid": contract_valid,
                "missing_fields": missing_fields,
                "error": error,
            }
        )

    # Candidate 1: default audio from GPTTrainerConfig()
    gpt_cfg_cls = selected_objects.get("GPTTrainerConfig")
    if gpt_cfg_cls is not None:
        try:
            cfg_obj = _construct_with_signature(gpt_cfg_cls, {})
            audio_obj = getattr(cfg_obj, "audio", None)
            ok, missing = _check_audio_contract(audio_obj)
            add_audio_candidate(
                name="default_trainer_cfg",
                source="GPTTrainerConfig().audio",
                available=True,
                instantiated=True,
                contract_valid=ok,
                missing_fields=missing,
            )
            if ok and selected_audio_strategy is None:
                selected_audio_strategy = "default_trainer_cfg"
        except Exception as exc:
            add_audio_candidate(
                name="default_trainer_cfg",
                source="GPTTrainerConfig().audio",
                available=True,
                instantiated=False,
                contract_valid=False,
                missing_fields=list(AUDIO_CONTRACT_REQUIRED),
                error=f"{type(exc).__name__}: {exc}",
            )
    else:
        add_audio_candidate(
            name="default_trainer_cfg",
            source="GPTTrainerConfig().audio",
            available=False,
            instantiated=False,
            contract_valid=False,
            missing_fields=list(AUDIO_CONTRACT_REQUIRED),
            error="GPTTrainerConfig not available",
        )

    # Candidate 2..4: class-based fallbacks
    class_candidates = [
        ("xtts_models_class", "XttsModelsAudioConfig"),
        ("gpt_trainer_class", "XttsAudioConfig"),
        ("base_audio_class", "BaseAudioConfig"),
    ]
    for strategy_name, key in class_candidates:
        cls = selected_objects.get(key)
        if cls is None:
            add_audio_candidate(
                name=strategy_name,
                source=key,
                available=False,
                instantiated=False,
                contract_valid=False,
                missing_fields=list(AUDIO_CONTRACT_REQUIRED),
                error=f"{key} not available",
            )
            continue
        try:
            audio_obj = _construct_with_signature(cls, dict(AUDIO_CFG_PAYLOAD_DEFAULT))
            ok, missing = _check_audio_contract(audio_obj)
            add_audio_candidate(
                name=strategy_name,
                source=f"{key}()",
                available=True,
                instantiated=True,
                contract_valid=ok,
                missing_fields=missing,
            )
            if ok and selected_audio_strategy is None:
                selected_audio_strategy = strategy_name
        except Exception as exc:
            add_audio_candidate(
                name=strategy_name,
                source=f"{key}()",
                available=True,
                instantiated=False,
                contract_valid=False,
                missing_fields=list(AUDIO_CONTRACT_REQUIRED),
                error=f"{type(exc).__name__}: {exc}",
            )

    report["audio_candidates"] = audio_candidates
    report["selected"]["audio_strategy"] = selected_audio_strategy
    if selected_audio_strategy is None and "AudioConfigContract" not in report["missing_required"]:
        report["missing_required"].append("AudioConfigContract")

    if report["missing_required"]:
        logger.error("API preflight failed; missing symbols: %s", ", ".join(report["missing_required"]))
    else:
        logger.info("API preflight OK; all required symbols found.")
    return report, selected_objects


def _load_model_args_from_base(base_model_dir: Path) -> dict[str, Any]:
    cfg_path = base_model_dir / "config.json"
    if not cfg_path.exists():
        return {}
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return data.get("model_args", {}) if isinstance(data, dict) else {}


def _extract_ljspeech_utt_id(audio_file: str) -> str | None:
    name = Path(audio_file).name
    if not name:
        return None
    utt_id = name
    while utt_id.lower().endswith(".wav"):
        utt_id = utt_id[:-4]
    return utt_id or None


def _looks_like_legacy_ljspeech_path(audio_file: str) -> bool:
    normalized = audio_file.replace("\\", "/")
    return "/wavs/wavs/" in normalized or normalized.endswith(".wav.wav")


def _normalize_legacy_ljspeech_paths(
    *,
    samples: list[dict[str, Any]],
    dataset_dir: Path,
    split_name: str,
    logger: logging.Logger,
) -> dict[str, Any]:
    fixed = 0
    unresolved: list[dict[str, str]] = []
    for idx, sample in enumerate(samples):
        audio_file = str(sample.get("audio_file", ""))
        if not audio_file or not _looks_like_legacy_ljspeech_path(audio_file):
            continue
        utt_id = _extract_ljspeech_utt_id(audio_file)
        if not utt_id:
            unresolved.append(
                {
                    "split": split_name,
                    "index": str(idx),
                    "audio_file": audio_file,
                    "reason": "cannot_extract_utt_id",
                }
            )
            continue
        recovered = dataset_dir / "wavs" / f"{utt_id}.wav"
        if recovered.exists():
            sample["audio_file"] = str(recovered)
            fixed += 1
            continue
        unresolved.append(
            {
                "split": split_name,
                "index": str(idx),
                "audio_file": audio_file,
                "recovered_candidate": str(recovered),
                "reason": "recovered_file_missing",
            }
        )

    if fixed > 0:
        logger.warning(
            "Detected legacy ljspeech CSV paths in %s split; auto-normalized %s sample(s) to dataset_dir/wavs/<utt_id>.wav.",
            split_name,
            fixed,
        )
    if unresolved:
        preview = unresolved[:5]
        logger.warning(
            "Failed to normalize %s legacy path(s) in %s split. First examples: %s",
            len(unresolved),
            split_name,
            json.dumps(preview, ensure_ascii=False),
        )
    return {
        "split": split_name,
        "fixed_count": fixed,
        "unresolved_count": len(unresolved),
        "unresolved_examples": unresolved[:20],
    }


def _default_audio_loader(path: str, sample_rate: int):
    try:
        xtts_module = importlib.import_module("TTS.tts.models.xtts")
        load_audio = getattr(xtts_module, "load_audio")
        return load_audio(path, sample_rate)
    except Exception:
        import torchaudio

        wav, src_rate = torchaudio.load(path)
        if src_rate != sample_rate:
            wav = torchaudio.functional.resample(wav, src_rate, sample_rate)
        return wav


def _build_eval_diagnostics(
    *,
    eval_samples: list[dict[str, Any]],
    default_language: str,
    sample_rate: int,
    max_wav_length: int | None,
    max_text_length: int | None,
    audio_loader: Callable[[str, int], Any],
    tokenizer_encode: Callable[[str, str], list[int]] | None = None,
) -> dict[str, Any]:
    reason_counts: Counter[str] = Counter()
    invalid_examples: list[dict[str, str]] = []
    valid_count = 0

    def add_invalid(sample: dict[str, Any], reason: str, detail: str) -> None:
        reason_counts[reason] += 1
        if len(invalid_examples) >= 20:
            return
        invalid_examples.append(
            {
                "audio_file": str(sample.get("audio_file", "")),
                "reason": reason,
                "detail": detail,
                "text_preview": str(sample.get("text", "")).strip()[:160],
            }
        )

    for sample in eval_samples:
        audio_file = str(sample.get("audio_file", ""))
        if not audio_file or not Path(audio_file).exists():
            add_invalid(sample, "missing_file", "audio_file does not exist")
            continue

        try:
            wav = audio_loader(audio_file, sample_rate)
        except Exception as exc:
            add_invalid(sample, "audio_load_error", f"{type(exc).__name__}: {exc}")
            continue

        try:
            wav_len = int(wav.shape[-1])
        except Exception:
            add_invalid(sample, "unknown", "audio tensor shape is invalid")
            continue

        if wav_len < int(0.5 * sample_rate):
            add_invalid(sample, "audio_too_short", f"wav_len={wav_len} < {int(0.5 * sample_rate)}")
            continue
        if max_wav_length is not None and wav_len > max_wav_length:
            add_invalid(sample, "audio_too_long", f"wav_len={wav_len} > max_wav_length={max_wav_length}")
            continue

        if tokenizer_encode is not None:
            sample_lang = str(sample.get("language") or default_language)
            text = str(sample.get("text", ""))
            try:
                tokens = tokenizer_encode(text, sample_lang)
            except Exception as exc:
                add_invalid(sample, "tokenizer_error", f"{type(exc).__name__}: {exc}")
                continue
            if max_text_length is not None and len(tokens) > max_text_length:
                add_invalid(sample, "text_too_long", f"text_tokens={len(tokens)} > max_text_length={max_text_length}")
                continue

        valid_count += 1

    total = len(eval_samples)
    known_reasons = [
        "missing_file",
        "audio_load_error",
        "audio_too_short",
        "audio_too_long",
        "text_too_long",
        "tokenizer_error",
        "unknown",
    ]
    diagnostics = {
        "eval_total": total,
        "eval_valid_count": valid_count,
        "eval_invalid_count": total - valid_count,
        "reason_counts": {reason: int(reason_counts.get(reason, 0)) for reason in known_reasons},
        "invalid_examples": invalid_examples,
        "thresholds": {
            "sample_rate": sample_rate,
            "min_wav_length_for_eval": int(0.5 * sample_rate),
            "max_wav_length": max_wav_length,
            "max_text_length": max_text_length,
        },
    }
    return diagnostics


def _build_reason_summary(reason_counts: dict[str, int]) -> str:
    non_zero = [f"{reason}={count}" for reason, count in reason_counts.items() if count > 0]
    return ", ".join(non_zero) if non_zero else "no detailed reasons available"


def _select_runtime_audio_config(
    *,
    trainer_cfg: Any,
    api_objects: dict[str, Any],
    logger: logging.Logger,
) -> tuple[Any | None, str | None, list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []

    def add(name: str, source: str, available: bool, instantiated: bool, contract_valid: bool, missing: list[str], error: str | None = None):
        candidates.append(
            {
                "name": name,
                "source": source,
                "available": available,
                "instantiated": instantiated,
                "contract_valid": contract_valid,
                "missing_fields": missing,
                "error": error,
            }
        )

    default_audio = getattr(trainer_cfg, "audio", None)
    ok, missing = _check_audio_contract(default_audio)
    add("default_trainer_cfg", "trainer_cfg.audio", True, True, ok, missing)
    if ok:
        return default_audio, "default_trainer_cfg", candidates

    class_candidates = [
        ("xtts_models_class", "XttsModelsAudioConfig"),
        ("gpt_trainer_class", "XttsAudioConfig"),
        ("base_audio_class", "BaseAudioConfig"),
    ]
    for strategy, key in class_candidates:
        cls = api_objects.get(key)
        if cls is None:
            add(strategy, key, False, False, False, list(AUDIO_CONTRACT_REQUIRED), f"{key} not available")
            continue
        try:
            audio_obj = _construct_with_signature(cls, dict(AUDIO_CFG_PAYLOAD_DEFAULT))
        except Exception as exc:
            add(
                strategy,
                key,
                True,
                False,
                False,
                list(AUDIO_CONTRACT_REQUIRED),
                f"{type(exc).__name__}: {exc}",
            )
            continue
        ok, missing = _check_audio_contract(audio_obj)
        add(strategy, f"{key}()", True, True, ok, missing)
        if ok:
            return audio_obj, strategy, candidates

    logger.error("No runtime audio candidate satisfies XTTS audio contract.")
    return None, None, candidates


def _run_xtts_training_api(
    *,
    dataset_dir: Path,
    base_model_dir: Path,
    run_dir: Path,
    run_name: str,
    language: str,
    batch_size: int,
    eval_batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    save_step: int,
    num_loader_workers: int,
    max_steps: int | None,
    device: str,
    logger: logging.Logger,
    api_objects: dict[str, Any],
    api_preflight_file: Path,
) -> tuple[str, Path]:
    BaseDatasetConfig = api_objects["BaseDatasetConfig"]
    GPTArgs = api_objects["GPTArgs"]
    GPTTrainer = api_objects["GPTTrainer"]
    GPTTrainerConfig = api_objects["GPTTrainerConfig"]
    Trainer = api_objects["Trainer"]
    TrainerArgs = api_objects["TrainerArgs"]
    load_tts_samples = api_objects["load_tts_samples"]

    model_args = _load_model_args_from_base(base_model_dir)
    gpt_args_kwargs = {
        "max_conditioning_length": 132300,
        "min_conditioning_length": 66150,
        "max_wav_length": 255995,
        "max_text_length": 200,
        "mel_norm_file": str(base_model_dir / "mel_stats.pth"),
        "dvae_checkpoint": str(base_model_dir / "dvae.pth"),
        "xtts_checkpoint": str(base_model_dir / "model.pth"),
        "tokenizer_file": str(base_model_dir / "vocab.json"),
        "gpt_num_audio_tokens": model_args.get("gpt_num_audio_tokens", 1026),
        "gpt_start_audio_token": model_args.get("gpt_start_audio_token", 1024),
        "gpt_stop_audio_token": model_args.get("gpt_stop_audio_token", 1025),
        "gpt_num_text_tokens": model_args.get("gpt_number_text_tokens", 6681),
        "gpt_start_text_token": model_args.get("gpt_start_text_token", 1),
        "gpt_stop_text_token": model_args.get("gpt_stop_text_token", 0),
        "use_masking_gt_prompt_approach": model_args.get("gpt_use_masking_gt_prompt_approach", True),
        "use_perceiver_resampler": model_args.get("gpt_use_perceiver_resampler", True),
    }
    gpt_args = _construct_with_signature(GPTArgs, gpt_args_kwargs)
    logger.info("Loaded model args from base checkpoint.")

    dataset_cfg = _construct_with_signature(
        BaseDatasetConfig,
        {
            "formatter": "ljspeech",
            "path": str(dataset_dir),
            "meta_file_train": "train.csv",
            "meta_file_val": "eval.csv",
            "language": language,
        },
    )

    # Build trainer config first, preserving native default audio from GPTTrainerConfig.
    trainer_cfg = _construct_with_signature(
        GPTTrainerConfig,
        {
            "output_path": str(run_dir),
            "run_name": run_name,
            "project_name": "vcft-xtts",
            "model_args": gpt_args,
            "batch_size": batch_size,
            "eval_batch_size": eval_batch_size,
            "grad_accum_steps": grad_accum_steps,
            "epochs": epochs,
            "save_step": save_step,
            "save_n_checkpoints": 1,
            "save_checkpoints": False,
            "print_step": 25,
            "plot_step": 200,
            "log_model_step": 1000,
            "mixed_precision": False,
            "datasets": [dataset_cfg],
            "num_loader_workers": num_loader_workers,
            "num_eval_loader_workers": 0,
            "run_eval": True,
            "test_sentences": [],
            "optimizer": "AdamW",
            "optimizer_params": {"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
            "lr": 5e-6,
            "lr_scheduler": "MultiStepLR",
            "lr_scheduler_params": {"milestones": [50000, 150000], "gamma": 0.5},
        },
    )
    if trainer_cfg is None:
        raise RuntimeError(
            f"Incompatible TTS API: failed to build GPTTrainerConfig. Check preflight report: {api_preflight_file}"
        )

    selected_audio, audio_strategy, audio_candidates = _select_runtime_audio_config(
        trainer_cfg=trainer_cfg,
        api_objects=api_objects,
        logger=logger,
    )
    if selected_audio is None or audio_strategy is None:
        raise RuntimeError(
            "Incompatible TTS API: AudioConfigContract is not satisfied by runtime candidates. "
            f"See {api_preflight_file}. Candidates: {json.dumps(audio_candidates, ensure_ascii=False)}"
        )
    trainer_cfg.audio = selected_audio
    logger.info("Audio strategy selected at runtime: %s", audio_strategy)

    try:
        logger.info("Loading dataset samples with BaseDatasetConfig...")
        train_samples, eval_samples = load_tts_samples(
            dataset_cfg,
            eval_split=True,
            eval_split_max_size=256,
            eval_split_size=0.2,
        )
    except Exception:
        logger.info("Fallback: loading dataset samples with list[BaseDatasetConfig]...")
        train_samples, eval_samples = load_tts_samples(
            [dataset_cfg],
            eval_split=True,
            eval_split_max_size=256,
            eval_split_size=0.2,
        )
    logger.info("Dataset loaded: train=%s eval=%s", len(train_samples), len(eval_samples))
    legacy_fix_train = _normalize_legacy_ljspeech_paths(
        samples=train_samples,
        dataset_dir=dataset_dir,
        split_name="train",
        logger=logger,
    )
    legacy_fix_eval = _normalize_legacy_ljspeech_paths(
        samples=eval_samples,
        dataset_dir=dataset_dir,
        split_name="eval",
        logger=logger,
    )

    tokenizer_encode = None
    tokenizer_error: str | None = None
    try:
        tok_module = importlib.import_module("TTS.tts.layers.xtts.tokenizer")
        voice_bpe = getattr(tok_module, "VoiceBpeTokenizer")
        tokenizer = voice_bpe(str(base_model_dir / "vocab.json"))
        tokenizer_encode = lambda text, lang: tokenizer.encode(text, lang)
    except Exception as exc:
        tokenizer_error = f"{type(exc).__name__}: {exc}"
        logger.warning("Tokenizer diagnostics are unavailable: %s", tokenizer_error)

    diagnostics_file = run_dir / "dataset_diagnostics.json"
    eval_diagnostics = _build_eval_diagnostics(
        eval_samples=eval_samples,
        default_language=language,
        sample_rate=int(getattr(trainer_cfg.audio, "sample_rate", 24000)),
        max_wav_length=getattr(gpt_args, "max_wav_length", None),
        max_text_length=getattr(gpt_args, "max_text_length", None),
        audio_loader=_default_audio_loader,
        tokenizer_encode=tokenizer_encode,
    )
    eval_diagnostics["legacy_path_normalization"] = {
        "train": legacy_fix_train,
        "eval": legacy_fix_eval,
    }
    if tokenizer_error:
        eval_diagnostics["warnings"] = [f"Tokenizer precheck is partially disabled: {tokenizer_error}"]
    diagnostics_file.write_text(json.dumps(eval_diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved dataset diagnostics to %s", diagnostics_file)

    if eval_diagnostics["eval_valid_count"] == 0:
        reason_summary = _build_reason_summary(eval_diagnostics["reason_counts"])
        raise RuntimeError(
            "No valid eval samples after precheck. "
            f"eval_total={eval_diagnostics['eval_total']}, invalid={eval_diagnostics['eval_invalid_count']}, "
            f"reasons: {reason_summary}. See {diagnostics_file}."
        )

    logger.info("Initializing GPTTrainer model from config...")
    model = GPTTrainer.init_from_config(trainer_cfg)
    trainer_args = _construct_with_signature(
        TrainerArgs,
        {
            "restore_path": None,
            "skip_train_epoch": False,
            "start_with_eval": True,
            "grad_accum_steps": grad_accum_steps,
            "max_steps": max_steps,
        },
    )

    trainer_init_sig = inspect.signature(Trainer)
    trainer_kwargs = {
        "args": trainer_args,
        "config": trainer_cfg,
        "output_path": str(run_dir),
        "model": model,
        "train_samples": train_samples,
        "eval_samples": eval_samples,
    }
    filtered = {k: v for k, v in trainer_kwargs.items() if k in trainer_init_sig.parameters}
    try:
        logger.info("Initializing Trainer with keyword arguments...")
        trainer = Trainer(**filtered)
    except TypeError:
        logger.info("Trainer kwargs init failed, trying positional init fallback...")
        trainer = Trainer(trainer_args, trainer_cfg, str(run_dir), model, train_samples, eval_samples)
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        logger.info("Enabled MPS fallback: PYTORCH_ENABLE_MPS_FALLBACK=1")
    logger.info("Starting trainer.fit()")
    trainer.fit()
    logger.info("Training finished successfully.")
    return audio_strategy, diagnostics_file


def _build_run_logger(run_dir: Path) -> tuple[logging.Logger, Path]:
    log_path = run_dir / "train.log"
    logger = logging.getLogger(f"vcft.train.{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path


def train_xtts(
    *,
    dataset_dir: Path,
    base_model_dir: Path,
    out_dir: Path,
    language: str,
    device: str,
    batch_size: int,
    eval_batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    save_step: int,
    num_loader_workers: int,
    max_steps: int | None,
    dry_run: bool = False,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if not (dataset_dir / "train.csv").exists():
        raise FileNotFoundError(f"Missing train split: {dataset_dir / 'train.csv'}")
    if not (base_model_dir / "model.pth").exists():
        raise FileNotFoundError(f"Missing base XTTS checkpoint: {base_model_dir / 'model.pth'}")

    selected_device = detect_torch_device(device)
    run_name = now_run_id("xtts")
    run_dir = ensure_dir(out_dir / run_name)
    logger, log_path = _build_run_logger(run_dir)
    train_plan_file = run_dir / "train_plan.json"

    train_plan = {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "dataset_dir": str(dataset_dir),
        "base_model_dir": str(base_model_dir),
        "language": language,
        "device": selected_device,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "epochs": epochs,
        "save_step": save_step,
        "num_loader_workers": num_loader_workers,
        "max_steps": max_steps,
        "dry_run": dry_run,
        "preflight_only": preflight_only,
        "log_file": str(log_path),
    }
    train_plan["warnings"] = []

    def _persist_plan() -> None:
        train_plan_file.write_text(
            json.dumps(train_plan, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _finalize(
        *,
        status: str,
        error: str | None = None,
        next_step: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        train_plan["status"] = status
        if error is not None:
            train_plan["error"] = error
        if next_step is not None:
            train_plan["next_step"] = next_step
        if extra:
            train_plan.update(extra)
        _persist_plan()
        return train_plan

    _persist_plan()
    logger.info("Created run directory: %s", run_dir)
    logger.info("Saved training plan to %s", train_plan_file)
    logger.info("Selected device: %s", selected_device)
    if max_steps is not None and save_step > max_steps:
        warning = (
            "save_step is greater than max_steps; this run may finish without emitting a checkpoint "
            f"(save_step={save_step}, max_steps={max_steps})."
        )
        train_plan["warnings"].append(warning)
        logger.warning(warning)

    ref_src = dataset_dir / "reference_speaker.wav"
    if ref_src.exists():
        ref_dst = run_dir / "reference_speaker.wav"
        ref_dst.write_bytes(ref_src.read_bytes())
        logger.info("Copied reference speaker wav: %s", ref_dst)
    else:
        logger.warning("reference_speaker.wav not found in dataset dir: %s", dataset_dir)

    logger.info("Running API preflight...")
    api_preflight, api_objects = _probe_xtts_training_api(logger)
    api_preflight_file = run_dir / "api_preflight.json"
    api_preflight_file.write_text(json.dumps(api_preflight, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved API preflight report to %s", api_preflight_file)
    train_plan["api_preflight_file"] = str(api_preflight_file)
    train_plan["api_preflight_status"] = "failed" if api_preflight["missing_required"] else "ok"
    train_plan["api_selected_symbols"] = api_preflight["selected"]
    train_plan["api_audio_strategy"] = api_preflight["selected"].get("audio_strategy")

    if api_preflight["missing_required"]:
        msg = (
            "Incompatible TTS API: missing required symbols: "
            + ", ".join(api_preflight["missing_required"])
            + f". See {api_preflight_file}"
        )
        logger.error(msg)
        return _finalize(status="failed_preflight", error=msg)

    if preflight_only:
        logger.info("Preflight-only mode enabled. Stopping before training.")
        return _finalize(
            status="preflight_completed",
            next_step="Run without --preflight-only to continue.",
        )

    if dry_run:
        logger.info("Dry-run mode enabled. Training loop was not started.")
        return _finalize(
            status="dry_run_completed",
            next_step="Run the same command without --dry-run to start actual training.",
        )

    start_t = perf_counter()
    diagnostics_file = run_dir / "dataset_diagnostics.json"
    try:
        runtime_audio_strategy, runtime_diagnostics_file = _run_xtts_training_api(
            dataset_dir=dataset_dir,
            base_model_dir=base_model_dir,
            run_dir=run_dir,
            run_name=run_name,
            language=language,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            grad_accum_steps=grad_accum_steps,
            epochs=epochs,
            save_step=save_step,
            num_loader_workers=num_loader_workers,
            max_steps=max_steps,
            device=selected_device,
            logger=logger,
            api_objects=api_objects,
            api_preflight_file=api_preflight_file,
        )
        train_plan["api_audio_strategy"] = runtime_audio_strategy
        train_plan["dataset_diagnostics_file"] = str(runtime_diagnostics_file)
    except Exception as exc:
        logger.exception("Training failed with an exception.")
        if diagnostics_file.exists():
            error = (
                f"{type(exc).__name__}: {exc}. "
                f"Dataset precheck details: {diagnostics_file}"
            )
            return _finalize(
                status="failed_runtime",
                error=error,
                next_step=f"Inspect {log_path}, {api_preflight_file}, and {diagnostics_file}",
                extra={"dataset_diagnostics_file": str(diagnostics_file)},
            )
        else:
            error = f"{type(exc).__name__}: {exc}"
            return _finalize(
                status="failed_runtime",
                error=error,
                next_step=f"Inspect {log_path} and {api_preflight_file}",
            )

    artifact_discovery = discover_xtts_artifacts(run_dir)
    if artifact_discovery.checkpoint_path is None:
        msg = build_missing_checkpoint_error(
            model_dir=run_dir,
            discovery=artifact_discovery,
            include_hint=True,
        )
        logger.error(msg)
        return _finalize(
            status="failed_no_checkpoint",
            error=msg,
            next_step=(
                "Rerun training with save settings that emit checkpoints "
                "(example: --save-step 1 --max-steps 5 for smoke-runs)."
            ),
            extra={"artifact_discovery": artifact_discovery.to_dict()},
        )

    elapsed = perf_counter() - start_t
    logger.info("Total training time: %.1f sec", elapsed)
    return _finalize(
        status="training_completed",
        extra={
            "elapsed_sec": round(elapsed, 2),
            "checkpoint_path": str(artifact_discovery.checkpoint_path),
            "checkpoint_dir": str(artifact_discovery.checkpoint_dir),
            "artifact_discovery": artifact_discovery.to_dict(),
        },
    )
