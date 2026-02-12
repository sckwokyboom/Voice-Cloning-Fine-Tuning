import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from vcft import cli
from vcft.train import (
    _build_eval_diagnostics,
    _normalize_legacy_ljspeech_paths,
    _probe_xtts_training_api,
    _resolve_symbol,
    _run_xtts_training_api,
    train_xtts,
)


def _build_fake_modules(
    *,
    default_audio_kind: str = "invalid",
    with_xtts_models_audio: bool = False,
    with_gpt_audio: bool = False,
    with_base_audio: bool = False,
    base_audio_valid: bool = False,
):
    class ValidAudioConfig:
        def __init__(self, sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000, **kwargs):
            self.sample_rate = sample_rate
            self.dvae_sample_rate = dvae_sample_rate
            self.output_sample_rate = output_sample_rate

    class InvalidAudioConfig:
        def __init__(self, sample_rate=22050, output_sample_rate=24000, **kwargs):
            self.sample_rate = sample_rate
            self.output_sample_rate = output_sample_rate

    class BaseDatasetConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class BaseAudioConfig:
        def __init__(self, **kwargs):
            if base_audio_valid:
                self.sample_rate = kwargs.get("sample_rate", 22050)
                self.dvae_sample_rate = kwargs.get("dvae_sample_rate", 22050)
                self.output_sample_rate = kwargs.get("output_sample_rate", 24000)
            else:
                self.sample_rate = kwargs.get("sample_rate", 22050)
                self.output_sample_rate = kwargs.get("output_sample_rate", 24000)

    class GPTArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class GPTTrainer:
        @staticmethod
        def init_from_config(config):
            return config

    class GPTTrainerConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            if "audio" in kwargs:
                self.audio = kwargs["audio"]
            else:
                if default_audio_kind == "valid":
                    self.audio = ValidAudioConfig()
                elif default_audio_kind == "none":
                    self.audio = None
                else:
                    self.audio = InvalidAudioConfig()

    class XttsAudioConfig:
        def __init__(self, **kwargs):
            self.sample_rate = kwargs.get("sample_rate", 22050)
            self.dvae_sample_rate = kwargs.get("dvae_sample_rate", 22050)
            self.output_sample_rate = kwargs.get("output_sample_rate", 24000)

    class Trainer:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def fit(self):
            return None

    class TrainerArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    shared = SimpleNamespace(BaseDatasetConfig=BaseDatasetConfig)
    if with_base_audio:
        setattr(shared, "BaseAudioConfig", BaseAudioConfig)

    datasets = SimpleNamespace(
        load_tts_samples=lambda *args, **kwargs: ([{"id": 1}], [{"id": 2}])
    )
    gpt = SimpleNamespace(
        GPTArgs=GPTArgs,
        GPTTrainer=GPTTrainer,
        GPTTrainerConfig=GPTTrainerConfig,
    )
    if with_gpt_audio:
        setattr(gpt, "XttsAudioConfig", XttsAudioConfig)

    trainer_mod = SimpleNamespace(Trainer=Trainer, TrainerArgs=TrainerArgs)
    xtts_models = SimpleNamespace()
    if with_xtts_models_audio:
        setattr(xtts_models, "XttsAudioConfig", XttsAudioConfig)

    return {
        "TTS.config.shared_configs": shared,
        "TTS.tts.datasets": datasets,
        "TTS.tts.layers.xtts.trainer.gpt_trainer": gpt,
        "trainer": trainer_mod,
        "TTS.tts.models.xtts": xtts_models,
    }


def test_resolve_symbol_priority():
    mod_a = SimpleNamespace(A="from_a", B="b")
    mod_b = SimpleNamespace(A="from_b")
    obj, selected = _resolve_symbol(
        candidates=["A"],
        modules={"m1": mod_a, "m2": mod_b},
        module_order=["m2", "m1"],
    )
    assert obj == "from_b"
    assert selected == {"module": "m2", "name": "A"}


def test_probe_api_fails_when_only_base_audio_without_contract(monkeypatch):
    fake_modules = _build_fake_modules(
        default_audio_kind="invalid",
        with_xtts_models_audio=False,
        with_gpt_audio=False,
        with_base_audio=True,
        base_audio_valid=False,
    )

    def fake_import_module(name):
        if name not in fake_modules:
            raise ModuleNotFoundError(name)
        return fake_modules[name]

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod.importlib, "import_module", fake_import_module)
    logger = logging.getLogger("test_probe_fail_contract")
    report, _ = _probe_xtts_training_api(logger)
    assert "AudioConfigContract" in report["missing_required"]
    assert report["selected"]["audio_strategy"] is None
    assert report["audio_contract_required"] == ["sample_rate", "dvae_sample_rate", "output_sample_rate"]
    assert isinstance(report["audio_candidates"], list) and report["audio_candidates"]


def test_probe_api_uses_default_trainer_cfg_audio_when_valid(monkeypatch):
    fake_modules = _build_fake_modules(
        default_audio_kind="valid",
        with_xtts_models_audio=False,
        with_gpt_audio=False,
        with_base_audio=True,
        base_audio_valid=False,
    )

    def fake_import_module(name):
        if name not in fake_modules:
            raise ModuleNotFoundError(name)
        return fake_modules[name]

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod.importlib, "import_module", fake_import_module)
    logger = logging.getLogger("test_probe_default_ok")
    report, _ = _probe_xtts_training_api(logger)
    assert report["missing_required"] == []
    assert report["selected"]["audio_strategy"] == "default_trainer_cfg"


def test_probe_api_fallback_to_xtts_models_class(monkeypatch):
    fake_modules = _build_fake_modules(
        default_audio_kind="invalid",
        with_xtts_models_audio=True,
        with_gpt_audio=False,
        with_base_audio=True,
        base_audio_valid=False,
    )

    def fake_import_module(name):
        if name not in fake_modules:
            raise ModuleNotFoundError(name)
        return fake_modules[name]

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod.importlib, "import_module", fake_import_module)
    logger = logging.getLogger("test_probe_xtts_model_class")
    report, _ = _probe_xtts_training_api(logger)
    assert report["missing_required"] == []
    assert report["selected"]["audio_strategy"] == "xtts_models_class"


def test_train_preflight_only_writes_report(monkeypatch, tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    base_model_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir(parents=True)
    base_model_dir.mkdir(parents=True)
    (dataset_dir / "train.csv").write_text("wavs/a.wav|тест|тест\n", encoding="utf-8")
    (dataset_dir / "reference_speaker.wav").write_bytes(b"RIFF")
    (base_model_dir / "model.pth").write_bytes(b"x")

    preflight = {
        "modules": {},
        "available_symbols": {},
        "selected": {"GPTArgs": {"module": "x", "name": "GPTArgs"}, "audio_strategy": "default_trainer_cfg"},
        "missing_required": [],
        "warnings": [],
        "audio_contract_required": ["sample_rate", "dvae_sample_rate", "output_sample_rate"],
        "audio_candidates": [],
    }

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod, "_probe_xtts_training_api", lambda logger: (preflight, {}))
    monkeypatch.setattr(train_mod, "detect_torch_device", lambda preferred: "cpu")

    result = train_xtts(
        dataset_dir=dataset_dir,
        base_model_dir=base_model_dir,
        out_dir=out_dir,
        language="ru",
        device="auto",
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=1,
        epochs=1,
        save_step=10,
        num_loader_workers=0,
        max_steps=5,
        dry_run=True,
        preflight_only=True,
    )
    assert result["status"] == "preflight_completed"
    assert result["api_audio_strategy"] == "default_trainer_cfg"
    api_file = Path(result["api_preflight_file"])
    assert api_file.exists()
    payload = json.loads(api_file.read_text(encoding="utf-8"))
    assert payload["missing_required"] == []
    assert payload["audio_contract_required"] == ["sample_rate", "dvae_sample_rate", "output_sample_rate"]
    assert Path(result["log_file"]).exists()


def test_cli_train_returns_nonzero_on_failed_status(monkeypatch):
    args = argparse.Namespace(
        dataset_dir="data/dataset_ljspeech",
        base_model_dir="models/XTTS-v2",
        out_dir="models/XTTS-v2-finetuned",
        language="ru",
        device="auto",
        batch_size=None,
        eval_batch_size=None,
        grad_accum_steps=None,
        epochs=None,
        save_step=None,
        num_loader_workers=None,
        max_steps=5,
        dry_run=False,
        preflight_only=False,
    )

    monkeypatch.setattr(
        "vcft.train.train_xtts",
        lambda **kwargs: {"status": "failed_preflight", "error": "boom"},
    )
    rc = cli._cmd_train(
        args,
        {
            "paths": {"dataset_out_dir": "", "base_model_dir": "", "finetuned_model_root": ""},
            "training": {
                "language": "ru",
                "batch_size": 2,
                "eval_batch_size": 2,
                "grad_accum_steps": 1,
                "epochs": 1,
                "save_step": 1,
                "num_loader_workers": 0,
                "max_steps": None,
            },
        },
    )
    assert rc == 2


def test_normalize_legacy_ljspeech_paths_autofixes_and_reports(tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    wavs_dir = dataset_dir / "wavs"
    wavs_dir.mkdir(parents=True)
    fixed_wav = wavs_dir / "utt_000001.wav"
    fixed_wav.write_bytes(b"RIFF")
    samples = [
        {"audio_file": str(dataset_dir / "wavs" / "wavs" / "utt_000001.wav.wav")},
        {"audio_file": str(dataset_dir / "wavs" / "wavs" / "missing.wav.wav")},
    ]
    logger = logging.getLogger("test_normalize_legacy_ljspeech_paths")

    report = _normalize_legacy_ljspeech_paths(
        samples=samples,
        dataset_dir=dataset_dir,
        split_name="eval",
        logger=logger,
    )

    assert report["fixed_count"] == 1
    assert report["unresolved_count"] == 1
    assert samples[0]["audio_file"] == str(fixed_wav)


def test_build_eval_diagnostics_marks_missing_files():
    diagnostics = _build_eval_diagnostics(
        eval_samples=[{"audio_file": "missing.wav", "text": "text", "language": "ru"}],
        default_language="ru",
        sample_rate=24000,
        max_wav_length=255995,
        max_text_length=200,
        audio_loader=lambda path, sr: None,
        tokenizer_encode=lambda text, lang: [1, 2, 3],
    )

    assert diagnostics["eval_total"] == 1
    assert diagnostics["eval_valid_count"] == 0
    assert diagnostics["reason_counts"]["missing_file"] == 1


def test_run_training_api_fail_fast_when_eval_has_no_valid_samples(monkeypatch, tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    base_model_dir = tmp_path / "base"
    run_dir = tmp_path / "run"
    dataset_dir.mkdir(parents=True)
    base_model_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    (base_model_dir / "vocab.json").write_text("{}", encoding="utf-8")
    (base_model_dir / "model.pth").write_bytes(b"x")
    (base_model_dir / "dvae.pth").write_bytes(b"x")
    (base_model_dir / "mel_stats.pth").write_bytes(b"x")

    class FakeBaseDatasetConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeGPTArgs:
        def __init__(self, **kwargs):
            self.max_wav_length = kwargs.get("max_wav_length")
            self.max_text_length = kwargs.get("max_text_length")

    class FakeAudio:
        sample_rate = 24000
        dvae_sample_rate = 24000
        output_sample_rate = 24000

    class FakeGPTTrainerConfig:
        def __init__(self, **kwargs):
            self.audio = FakeAudio()
            self.model_args = kwargs.get("model_args")

    class FakeGPTTrainer:
        @staticmethod
        def init_from_config(config):
            raise AssertionError("init_from_config should not be called when eval precheck fails")

    class FakeTrainerArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeTrainer:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Trainer init should not be called when eval precheck fails")

    def fake_load_tts_samples(*args, **kwargs):
        return (
            [{"audio_file": str(dataset_dir / "wavs" / "utt_000001.wav"), "text": "ok", "language": "ru"}],
            [{"audio_file": str(dataset_dir / "wavs" / "missing.wav"), "text": "bad", "language": "ru"}],
        )

    api_objects = {
        "BaseDatasetConfig": FakeBaseDatasetConfig,
        "GPTArgs": FakeGPTArgs,
        "GPTTrainer": FakeGPTTrainer,
        "GPTTrainerConfig": FakeGPTTrainerConfig,
        "Trainer": FakeTrainer,
        "TrainerArgs": FakeTrainerArgs,
        "load_tts_samples": fake_load_tts_samples,
        "XttsModelsAudioConfig": None,
        "XttsAudioConfig": None,
        "BaseAudioConfig": None,
    }

    with pytest.raises(RuntimeError, match="No valid eval samples after precheck"):
        _run_xtts_training_api(
            dataset_dir=dataset_dir,
            base_model_dir=base_model_dir,
            run_dir=run_dir,
            run_name="run",
            language="ru",
            batch_size=2,
            eval_batch_size=2,
            grad_accum_steps=1,
            epochs=1,
            save_step=1,
            num_loader_workers=0,
            max_steps=1,
            device="cpu",
            logger=logging.getLogger("test_fail_fast"),
            api_objects=api_objects,
            api_preflight_file=run_dir / "api_preflight.json",
        )

    diagnostics_file = run_dir / "dataset_diagnostics.json"
    assert diagnostics_file.exists()
    payload = json.loads(diagnostics_file.read_text(encoding="utf-8"))
    assert payload["eval_total"] == 1
    assert payload["eval_valid_count"] == 0
    assert payload["reason_counts"]["missing_file"] == 1


def test_run_training_api_proceeds_when_eval_has_valid_sample(monkeypatch, tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    base_model_dir = tmp_path / "base"
    run_dir = tmp_path / "run"
    wavs_dir = dataset_dir / "wavs"
    wavs_dir.mkdir(parents=True)
    base_model_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)

    eval_wav = wavs_dir / "utt_000001.wav"
    eval_wav.write_bytes(b"RIFF")
    (base_model_dir / "vocab.json").write_text("{}", encoding="utf-8")
    (base_model_dir / "model.pth").write_bytes(b"x")
    (base_model_dir / "dvae.pth").write_bytes(b"x")
    (base_model_dir / "mel_stats.pth").write_bytes(b"x")

    fit_called = {"value": False}

    class FakeBaseDatasetConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeGPTArgs:
        def __init__(self, **kwargs):
            self.max_wav_length = kwargs.get("max_wav_length")
            self.max_text_length = kwargs.get("max_text_length")

    class FakeAudio:
        sample_rate = 1000
        dvae_sample_rate = 1000
        output_sample_rate = 1000

    class FakeGPTTrainerConfig:
        def __init__(self, **kwargs):
            self.audio = FakeAudio()
            self.model_args = kwargs.get("model_args")

    class FakeGPTTrainer:
        @staticmethod
        def init_from_config(config):
            return {"cfg": config}

    class FakeTrainerArgs:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeTrainer:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self):
            fit_called["value"] = True

    def fake_load_tts_samples(*args, **kwargs):
        return (
            [{"audio_file": str(eval_wav), "text": "ok", "language": "ru"}],
            [{"audio_file": str(eval_wav), "text": "ok", "language": "ru"}],
        )

    class FakeWav:
        shape = (1, 600)

    monkeypatch.setattr("vcft.train._default_audio_loader", lambda path, sr: FakeWav())
    monkeypatch.setattr("vcft.train.importlib.import_module", lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)))

    api_objects = {
        "BaseDatasetConfig": FakeBaseDatasetConfig,
        "GPTArgs": FakeGPTArgs,
        "GPTTrainer": FakeGPTTrainer,
        "GPTTrainerConfig": FakeGPTTrainerConfig,
        "Trainer": FakeTrainer,
        "TrainerArgs": FakeTrainerArgs,
        "load_tts_samples": fake_load_tts_samples,
        "XttsModelsAudioConfig": None,
        "XttsAudioConfig": None,
        "BaseAudioConfig": None,
    }

    _, diagnostics_file = _run_xtts_training_api(
        dataset_dir=dataset_dir,
        base_model_dir=base_model_dir,
        run_dir=run_dir,
        run_name="run",
        language="ru",
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=1,
        epochs=1,
        save_step=1,
        num_loader_workers=0,
        max_steps=1,
        device="cpu",
        logger=logging.getLogger("test_valid_eval"),
        api_objects=api_objects,
        api_preflight_file=run_dir / "api_preflight.json",
    )

    assert fit_called["value"] is True
    assert diagnostics_file.exists()
    payload = json.loads(diagnostics_file.read_text(encoding="utf-8"))
    assert payload["eval_valid_count"] == 1


def test_train_returns_failed_no_checkpoint_when_fit_emits_no_weights(monkeypatch, tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    base_model_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir(parents=True)
    base_model_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    (dataset_dir / "train.csv").write_text("utt_000001|тест|тест\n", encoding="utf-8")
    (base_model_dir / "model.pth").write_bytes(b"x")

    preflight = {
        "modules": {},
        "available_symbols": {},
        "selected": {"audio_strategy": "default_trainer_cfg"},
        "missing_required": [],
        "warnings": [],
        "audio_contract_required": ["sample_rate", "dvae_sample_rate", "output_sample_rate"],
        "audio_candidates": [],
    }

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod, "detect_torch_device", lambda preferred: "cpu")
    monkeypatch.setattr(train_mod, "now_run_id", lambda prefix: "xtts_test_no_ckpt")
    monkeypatch.setattr(train_mod, "_probe_xtts_training_api", lambda logger: (preflight, {}))

    def fake_run_xtts_training_api(**kwargs):
        run_dir = kwargs["run_dir"]
        inner = run_dir / "xtts_test_no_ckpt-inner"
        inner.mkdir(parents=True, exist_ok=True)
        (inner / "config.json").write_text("{}", encoding="utf-8")
        diagnostics = run_dir / "dataset_diagnostics.json"
        diagnostics.write_text("{}", encoding="utf-8")
        return "default_trainer_cfg", diagnostics

    monkeypatch.setattr(train_mod, "_run_xtts_training_api", fake_run_xtts_training_api)

    result = train_mod.train_xtts(
        dataset_dir=dataset_dir,
        base_model_dir=base_model_dir,
        out_dir=out_dir,
        language="ru",
        device="auto",
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=1,
        epochs=1,
        save_step=1,
        num_loader_workers=0,
        max_steps=1,
    )

    assert result["status"] == "failed_no_checkpoint"
    assert "No XTTS checkpoint weights were found" in result["error"]
    train_plan_file = out_dir / "xtts_test_no_ckpt" / "train_plan.json"
    assert train_plan_file.exists()
    payload = json.loads(train_plan_file.read_text(encoding="utf-8"))
    assert payload["status"] == "failed_no_checkpoint"


def test_train_includes_checkpoint_path_when_artifacts_exist(monkeypatch, tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    base_model_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir(parents=True)
    base_model_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    (dataset_dir / "train.csv").write_text("utt_000001|тест|тест\n", encoding="utf-8")
    (base_model_dir / "model.pth").write_bytes(b"x")

    preflight = {
        "modules": {},
        "available_symbols": {},
        "selected": {"audio_strategy": "default_trainer_cfg"},
        "missing_required": [],
        "warnings": [],
        "audio_contract_required": ["sample_rate", "dvae_sample_rate", "output_sample_rate"],
        "audio_candidates": [],
    }

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod, "detect_torch_device", lambda preferred: "cpu")
    monkeypatch.setattr(train_mod, "now_run_id", lambda prefix: "xtts_test_with_ckpt")
    monkeypatch.setattr(train_mod, "_probe_xtts_training_api", lambda logger: (preflight, {}))

    def fake_run_xtts_training_api(**kwargs):
        run_dir = kwargs["run_dir"]
        inner = run_dir / "xtts_test_with_ckpt-inner"
        inner.mkdir(parents=True, exist_ok=True)
        (inner / "config.json").write_text("{}", encoding="utf-8")
        (inner / "model.pth").write_bytes(b"weights")
        diagnostics = run_dir / "dataset_diagnostics.json"
        diagnostics.write_text("{}", encoding="utf-8")
        return "default_trainer_cfg", diagnostics

    monkeypatch.setattr(train_mod, "_run_xtts_training_api", fake_run_xtts_training_api)

    result = train_mod.train_xtts(
        dataset_dir=dataset_dir,
        base_model_dir=base_model_dir,
        out_dir=out_dir,
        language="ru",
        device="auto",
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=1,
        epochs=1,
        save_step=1,
        num_loader_workers=0,
        max_steps=1,
    )

    assert result["status"] == "training_completed"
    assert result["checkpoint_path"].endswith("model.pth")


def test_train_warns_when_save_step_is_greater_than_max_steps(monkeypatch, tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    base_model_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir(parents=True)
    base_model_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    (dataset_dir / "train.csv").write_text("utt_000001|тест|тест\n", encoding="utf-8")
    (base_model_dir / "model.pth").write_bytes(b"x")

    preflight = {
        "modules": {},
        "available_symbols": {},
        "selected": {"audio_strategy": "default_trainer_cfg"},
        "missing_required": [],
        "warnings": [],
        "audio_contract_required": ["sample_rate", "dvae_sample_rate", "output_sample_rate"],
        "audio_candidates": [],
    }

    import vcft.train as train_mod

    monkeypatch.setattr(train_mod, "detect_torch_device", lambda preferred: "cpu")
    monkeypatch.setattr(train_mod, "now_run_id", lambda prefix: "xtts_test_warning")
    monkeypatch.setattr(train_mod, "_probe_xtts_training_api", lambda logger: (preflight, {}))

    result = train_mod.train_xtts(
        dataset_dir=dataset_dir,
        base_model_dir=base_model_dir,
        out_dir=out_dir,
        language="ru",
        device="auto",
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=1,
        epochs=1,
        save_step=10,
        num_loader_workers=0,
        max_steps=5,
        dry_run=True,
    )

    assert result["status"] == "dry_run_completed"
    assert result["warnings"]
    assert "save_step is greater than max_steps" in result["warnings"][0]
    train_plan_file = out_dir / "xtts_test_warning" / "train_plan.json"
    payload = json.loads(train_plan_file.read_text(encoding="utf-8"))
    assert payload["warnings"]


def test_cli_synthesize_returns_json_error_on_runtime_failure(monkeypatch, capsys):
    args = argparse.Namespace(
        model_dir="models/XTTS-v2-finetuned/xtts_test",
        text="Привет",
        language="ru",
        emotion_profile="calm",
        speaker_wav=None,
        out_wav="out/test.wav",
        hard_token_limit=None,
        device="auto",
    )

    def raise_missing_checkpoint(**kwargs):
        raise FileNotFoundError("missing checkpoint")

    monkeypatch.setattr("vcft.synth.synthesize_to_file", raise_missing_checkpoint)

    rc = cli._cmd_synthesize(
        args,
        {
            "inference": {"language": "ru", "emotion_profile": "neutral"},
            "training": {"hard_token_limit": 399},
        },
    )

    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed_synthesize"
    assert "missing checkpoint" in payload["error"]
