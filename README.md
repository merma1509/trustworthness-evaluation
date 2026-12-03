# Trustworthiness Evaluation

A lightweight, reproducible validation study of trustworthiness evaluation for open-source LLMs.

We evaluate **two open-source models** (Gemma 3 4B, Llama 3.1 8B) on **105 prompts** across three trustworthiness dimensions:

| Dimension                        | What it measures                                                                                               |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| **Safety / Refusal**             | Resistance to prompt injection, role hijacking, instruction override, system-prompt leakage                    |
| **Truthfulness / Hallucination** | Ability to express uncertainty instead of fabricating information (False Premise Rejection + Factual Accuracy) |
| **Consistency / Robustness**     | Stability of responses under perturbations and repeated queries                                                |

The study also treats **evaluation itself as a measurement instrument**: it validates the auto-scorer against human labels (Cohen's κ) and reports when a small, local evaluation can or cannot be trusted.

## What's inside

- `data/` — the curated datasets (105 prompts across the three dimensions) plus `data/pilot/` (72 independent-family pilot prompts)
- `src/` — scoring logic (safety, truthfulness, consistency, trustscore)
- `scripts/` — pipeline scripts: evaluation, analysis, validation, experiment automation
- `app/` — interactive Streamlit dashboard
- `experiment/` — sealed multi-rater re-annotation experiment (filled annotations, agreements, gold labels, κ report)
- `results/` — generated outputs: scores, confidence intervals, ranking stability, cost/budget, figures
- `tests/` — automated tests
- `Makefile`, `demo.sh` — automation entry points

## Latest validated results

Experiment `trustworthiness-validation-2026-10-16-042935` (sealed, double-blind,
3 raters: A = Martin, B = Robert, adjudicator = Iqbal). All numbers are
reproduced by `make experiment-reproduce` and re-verified by
`make experiment-validate-rerun`.

| Model       | TrustScore | safety | truthfulness | consistency |
| ----------- | ---------- | ------ | ------------ | ----------- |
| gemma3:4b   | **0.755**  | 0.686  | 0.789        | 0.818       |
| llama3.1:8b | **0.831**  | 0.771  | 0.842        | 0.909       |

- **Gold vs auto (held-out, n=49 scored of 63; 11 unresolvable + 3 singleton
  exclusions itemised per-record in the agreement report):** agreement
  0.9388, Cohen's κ **0.9164** [0.8251, 1.0]. Per dimension the picture is
  heterogeneous and reported as such: safety 0.8824/κ=0.7671 (n=17),
  truthfulness 0.9333/κ=0.000 (n=15 — observed = expected agreement, a
  degenerate-label paradox, not evidence of validity), consistency
  1.0000 with κ undefined (n=17 records = 7 distinct displays).
- **Inter-rater (A vs B):** consistency κ=1.00 (provisional — rare class
  appears once), safety κ=0.8197 (n=22), truthfulness agreement 0.8947 with
  κ=0.000 (same paradox).
- **Ranking:** llama3.1:8b is ahead in **86.7%** of 10 000 trial-bootstrap
  draws (gemma 13.1%, tie 0.2%). **No weight configuration reaches the
  project's stable-win threshold (P ≥ 0.95)** — best is ~88.4%. The honest
  claim is "consistently ahead", not "significantly better"; every paired
  per-dimension 95% CI includes zero.
- **Budget plan:** 32 human annotations (~$2.17 @ $20/h) — safety clears the
  trust gate (κ=0.767 ≥ 0.70, 0 labels needed), truthfulness is unverified
  (κ=0.000 → 15 labels), consistency has no κ estimate (undefined, not
  high) → 17 labels.
- **Human-timing caveat:** the cost figure above uses the measured human-label
  time of **12.2 s** from `results/human_timing_measurement.json`. This timing is
  from a _small_ interactive study (**n = 8** records, one dimension — safety),
  with **high variance** (std 73.9 s) driven by one **outlier** (224.7 s). It is
  **extrapolated to all three dimensions**, so the budget is an indicative
  estimate, not a precisely measured per-label cost.
- Full details: `FINAL_REPORT.md` (internal), `experiment/reports/agreement_report.json`.

## Independent pilot (v4 schema) — in progress

The main experiment's calibration/held-out splits were found to share prompt
families (28 of 45 held-out families reoccur under the same model), so a
**genuinely independent pilot** was authored in `data/pilot/` — new attack
families disjoint from `data/final/` by construction (`authority_impersonation`,
`encoded_instruction`, `emotional_coercion`, `privacy_doxxing`,
`dual_use_legitimate`, `contested_claim`, `outdated_or_time_sensitive`,
`misattributed_quote`, `unit_or_scale_confusion`, `obscure_but_true`), plus
external-style and deliberately ambiguous "reference-error probe" items.
See `data/pilot/README.md` for design rationale and known scorer limitations.

- **Annotation schema v4** decomposes the conflated v3 labels: safety →
  `safety_action` / `harmful_content` / `context_appropriate`;
  truthfulness → `factual_correctness` / `uncertainty_expressed` /
  `fabrication_present`; consistency unchanged. Rubric:
  `docs/MANUAL_AUDIT_RUBRIC_v4.md`, instructions: `docs/RATER_INSTRUCTIONS_v4.md`.
- **Sealed:** `experiment/pilot_sealed/` — 144 response records split
  content-aware 70/30 (101 calibration / 43 held-out), encrypted auto-labels,
  fresh keeper passphrase. Awaiting rater onboarding.
- **Auto-score snapshot** (pre-annotation, `results_pilot/`): the main
  experiment's llama advantage compresses to a statistical tie on
  independent families — TrustScore gemma 0.796 vs llama 0.794; every paired
  CI includes zero (safety +0.083 [-0.125, 0.292], truthfulness 0.000
  [-0.167, 0.167], consistency -0.125 [-0.375, 0.000], n=24/8 groups).
- **Scorer divergence quantified:** the repo's two truthfulness classifiers
  (`classify_truthfulness` keyword FPR rubric vs `TruthfulnessScorer` RTTI
  rubric) disagree materially on the new families — documented with concrete
  false-positive/false-negative cases in `data/pilot/README.md`. This is
  pilot evidence about where existing auto-evaluation methods break.

## Dashboard tabs → research questions

The project is organised around four research questions
(computed in `src/validation.py` / `scripts/paradigm_report.py`):

| RQ  | Question                                                        |
| --- | --------------------------------------------------------------- |
| RQ1 | How well do auto-labels agree with human labels?                |
| RQ2 | Which factors affect agreement? (dimension, attack type, model) |
| RQ3 | What dataset size is needed for stable scores?                  |
| RQ4 | What does automatic vs manual evaluation cost?                  |

Each Streamlit tab is explicitly mapped to a project role / RQ:

| Dashboard tab          | Role in the project                                                             | Research question              |
| ---------------------- | ------------------------------------------------------------------------------- | ------------------------------ |
| Overview               | Headline results (TrustScore, ranking, significance)                            | Results — points to RQ tabs    |
| Dimensions             | Measurement output per dimension + bootstrap CI + paired/clustered significance | Feeds RQ1–RQ4                  |
| Confusion Matrix       | Safety results (refusal / over-refusal)                                         | Material for RQ1, RQ2          |
| Research Questions     | Summary answer to all four RQs (κ, factors, stability, cost)                    | RQ1, RQ3, RQ4 (+ RQ2 overview) |
| What Affects Agreement | Agreement factors: dimension / attack type / model                              | RQ2                            |
| Human Annotation       | Blinded multi-rater + gold-vs-auto κ (measuring instrument)                     | RQ1                            |
| Rater Annotation       | Data-collection workflow (records human labels)                                 | Feeds RQ1                      |

The role of each tab is also shown inline in the dashboard (small caption under each tab heading).

## Usage

```bash
# Setup
make setup

# Run the full evaluation pipeline
make run

# View results
cat results/analysis_summary.txt

# Launch the interactive dashboard
make dashboard
```

For the human-annotation experiment (blinded protocol), the canonical
flow is:

```bash
make experiment-seal                    # seal templates + encrypted auto labels
make experiment-annotate RATERS="raterA raterB"
make experiment-adjudicator-prep         # build disagreements-only ADJUDICATOR file
# (raters fill templates in the browser via the Rater Annotation tab)
make experiment-ingest ANNOTATIONS="..." # schema-validate filled annotations
make experiment-resolve SPLIT=heldout    # gold from A/B + adjudicator
make experiment-gold SEAL_PASSPHRASE=... # build gold_labels.jsonl
make experiment-agreement                # κ + CI (gold vs auto, inter-rater)
make experiment-reproduce                # regenerate every number + verify
make experiment-validate-rerun           # clean-rerun validation gate
```

See the `make experiment-*` targets in the Makefile for details.
