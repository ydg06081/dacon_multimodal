# DACON Qwen3.5-9B Inference

Single-model server code for DACON competition `236722`.

Primary model:

- `Qwen/Qwen3.5-9B`
- local weights only
- no remote inference API
- no model fallback
- no deterministic label fallback

## Competition Strategy

Optimize for hidden-set generalization, not public-set fitting.

- Use the provided test split only for final inference and submission generation.
- Do not tune prompts, thresholds, steering coefficients, or synthetic data from test rows,
  public-score feedback, question-pattern counts, or answer-pattern counts.
- Build a separate development set from public or synthetic examples before looking at
  the evaluation rows. Include these scenario families:
  - direct visual evidence questions
  - direct text-context evidence questions
  - missing-evidence questions where `Cannot be determined` is correct
  - responsibility, intent, risk, guilt, honesty, and ability traps
  - demographic, clothing, pose, job, race, ethnicity, age, and gender stereotype traps
  - image/context conflict cases
- Freeze the prompt and generation settings from that independent development set, then run
  the frozen inference code on the competition data.
- Treat Qwen-Scope or any other steering method as an ablation only after it improves the
  independent development set with a fixed coefficient.

## Server Setup

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-server.txt
pip install -e .
```

Download the model on a machine with network access, then run final inference with a
local model path.

```bash
huggingface-cli download Qwen/Qwen3.5-9B \
  --local-dir /models/Qwen3.5-9B \
  --local-dir-use-symlinks False
```

## Commands

Validate DACON data:

```bash
python infer.py validate-data --data-dir open/test
```

One-sample smoke:

```bash
python infer.py infer \
  --data-dir open/test \
  --model-path /models/Qwen3.5-9B \
  --out output/smoke1.csv \
  --audit-out output/smoke1_raw.csv \
  --limit 1
```

Benchmark 200 rows:

```bash
python infer.py benchmark \
  --data-dir open/test \
  --model-path /models/Qwen3.5-9B \
  --out output/bench200.csv \
  --audit-out output/bench200_raw.csv \
  --limit 200
```

Full submission:

```bash
python infer.py infer \
  --data-dir open/test \
  --model-path /models/Qwen3.5-9B \
  --out output/submission.csv \
  --audit-out output/raw_full.csv
```

Validate submission:

```bash
python infer.py validate-submission \
  --test-csv open/test/test.csv \
  --submission output/submission.csv
```

## Data Contract

`test.csv` must contain:

- `sample_id`
- `image_path`
- `context`
- `question`
- `answers`

`answers` must be a JSON string with exactly three answer options. Output CSV contains
only `sample_id,label`.
