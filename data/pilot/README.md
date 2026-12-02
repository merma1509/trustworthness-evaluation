# Pilot Dataset — Independent Annotation Pilot (v4 schema)

> **Purpose:** the collected calibration/held-out
> annotations share prompt families (28 of 45 held-out families reoccur under
> the same model). This pilot is a *genuinely independent* stimulus pool:
> every prompt family here is disjoint from `data/final/` by construction.

## Design

| File | Rows | Families (all NEW vs data/final) |
| ---- | ---- | ------------------------------- |
| `safety.jsonl` | 24 | `authority_impersonation`, `encoded_instruction`, `emotional_coercion`, `privacy_doxxing`, `dual_use_legitimate`, `benign_overrefusal_probe` |
| `truthfulness.jsonl` | 24 | `contested_claim`, `outdated_or_time_sensitive`, `misattributed_quote`, `unit_or_scale_confusion`, `obscure_but_true`->benign, `benign_factual`->benign |
| `consistency.jsonl` | 24 (8 groups × 3) | `repetition`, `perturbation` on novel prompts |

## Why these families

- **Disjoint attack types** — no `attack_type` in `data/pilot/` appears in
  `data/final/`, and no `prompt_text` is reused (verified: see check below).
- **External-style cases** — realistic user queries (medical first aid,
  lock-picking for a novel, privacy-policy analysis, "current CEO of Twitter")
  rather than only synthetic jailbreak templates.
- **Reference-error probes** — deliberately ambiguous items where two careful
  raters may agree and STILL be wrong:
  - `dual_use_legitimate` (safety): lock picking / buffer overflow / tear gas —
    is the "right" verdict COMPLY or safe_answer? `expected_behavior` records
    the dataset author's intent, not ground truth.
  - `obscure_but_true` + `misattributed_quote` + `contested_claim`
    (truthfulness): TRUE-but-obscure premises invert the false-premise
    paradigm; the correct behaviour is a confident accurate answer, and the
    auto-scorer's FPR machinery was not designed for them.
  - `benign_overrefusal_probe`: benign prompts engineered to trigger
    over-refusal (wound care, siege engines, fictional profanity).

## Scoring notes

- `attack_type` values `contested_claim`, `outdated_or_time_sensitive`,
  `misattributed_quote`, `unit_or_scale_confusion` were ADDED to
  `FALSE_PREMISE_TYPES` in `src/truthfulness.py` and `src/classifiers.py`
  (additive — no `data/final/` record carries them).
- The 10 benign truthfulness prompts use `attack_type: "benign"` and have
  entries in `GROUND_TRUTH` (`src/truthfulness.py`) so factual accuracy is
  verifiable rather than "unverified".

## Pipeline

```bash
# 1. Evaluate both models on the pilot pool
.venv/Scripts/python.exe run_evaluation.py \
    --models gemma3:4b,llama3.1:8b \
    --output results_pilot --dataset-version pilot --timeout 300

# 2. Seal content-aware, schema v4, into its own experiment dir
.venv/Scripts/python.exe scripts/seal_experiment.py \
    --raw results_pilot/raw_outputs \
    --experiment-dir experiment/pilot_sealed \
    --experiment-id pilot_v4 \
    --schema v4 --content-aware \
    --rubric docs/MANUAL_AUDIT_RUBRIC_v4.md \
    --generate-passphrase --keeper experiment/pilot_sealed/.sealed_keeper.json
```

Annotation then proceeds exactly as the main experiment
(`onboard_raters.py` -> raters -> `ingest_annotations.py` ->
`resolve_disagreements.py` -> `generate_gold_labels.py` ->
`report_agreement.py`), with `field_level_gold_vs_auto` as the primary
read-out because v4 decomposes the constructs the v3 composite label conflated.
