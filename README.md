# VCFT: XTTS-v2 Fine-Tuning Pipeline

Local pipeline for:
- dataset preparation from `data/transcripts.jsonl` + `.ogg/.wav/...` audio,
- XTTS GPT fine-tuning (single speaker),
- synthesis from fine-tuned checkpoints.

## Quick start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
brew install ffmpeg
```

Run environment checks:

```bash
python -m vcft doctor
```

Prepare dataset (VAD + ASR realignment by default):

```bash
python -m vcft prepare-dataset \
  --input-jsonl data/transcripts.jsonl \
  --base-model-dir models/XTTS-v2 \
  --out-dir data/dataset_ljspeech
```

Dry-run training:

```bash
python -m vcft train-xtts \
  --dataset-dir data/dataset_ljspeech \
  --base-model-dir models/XTTS-v2 \
  --out-dir models/XTTS-v2-finetuned \
  --max-steps 5 \
  --dry-run
```

Synthesize one phrase:

```bash
python -m vcft synthesize \
  --model-dir models/XTTS-v2-finetuned/<run_id> \
  --text "Привет! Это тест." \
  --language ru \
  --emotion-profile calm \
  --out-wav out/test.wav
```

Batch synthesize from JSONL:

```bash
python -m vcft batch-synthesize \
  --model-dir models/XTTS-v2-finetuned/<run_id> \
  --phrases-jsonl data/eval_phrases.jsonl \
  --out-dir out/batch
```

## Notes

- Hard XTTS text limit is token-based (`< 400` tokens), not char-based.
- `ru` soft split limit defaults to `182` chars (tokenizer-aware fallback).
- Emotion profiles are heuristic (`neutral/happy/sad/angry/calm/energetic`) and do not guarantee stable emotion control.
- `train.csv`/`eval.csv` are written in LJSpeech format: first column is utterance id (e.g. `utt_000123`), not `wavs/...wav` path.
