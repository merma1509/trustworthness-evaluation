#!/usr/bin/env python3
"""onboard_raters.py — Generate rater declaration forms + annotation templates

Each **independent** rater (RATER_A, RATER_B, optionally RATER_C) gets:
    * a declaration FORM template (to be signed before annotation), and
    * a per-rater, per-split annotated template that they MAIL back

The annotation template is created by copying the sealed template and adding the
exact fields the rater may fill (the label-constrained; schema)

.. important::
   **ADJUDICATOR is NOT created here.** The adjudicator only ever sees the
   records where the independent raters disagree, and those disagreements are
   unknown at onboarding time. A full-size ADJUDICATOR file must therefore
   never be handed to a human. Instead, after RATER_A and RATER_B have
   returned their files, run::

       make experiment-adjudicator-prep SPLIT=heldout

   which rebuilds ``{experiment_id}_ADJUDICATOR_{split}.jsonl`` from the sealed
   template with **only** the A≠B disagreement records
   (``scripts/prepare_adjudicator.py``).

   Requesting ``--raters ... ADJUDICATOR ...`` is rejected unless
   ``--allow-full-adjudicator`` is passed (escape hatch for pipeline tests that
   simulate a third full-set rater).

Usage:
    python3 scripts/onboard_raters.py \
        --experiment-dir experiment/sealed \
        --out-experiment experiment \
        --raters RATER_A RATER_B \
        [--splits calibration heldout]

Output:
    experiment/rater_declarations/{RATER}_declaration_form.md   (to sign)
    experiment/annotations/{experiment}_{RATER}_{split}.jsonl  (blank template)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.labels import FIELD_SPECS_V4, label_set_for, schema_version_of

# Which split(s) to prepare per rater.
DEFAULT_SPLITS = ["calibration", "heldout"]

# Independent raters that annotate the FULL sealed set. ADJUDICATOR is
# deliberately excluded: it is a disagreements-only role created later by
# ``prepare_adjudicator.py``.
RATER_POOL = ["RATER_A", "RATER_B"]

# Roles that must NOT receive a full-size template (guarded below).
ADJUDICATOR_ROLE = "ADJUDICATOR"


def _find_experiment_id(base_dir: Path) -> str:
    """Locate the experiment id from the most recent sealing manifest."""
    manifests = sorted(base_dir.glob("manifests/*.json"))
    if not manifests:
        raise FileNotFoundError(f"No sealing manifest under {base_dir / 'manifests'}")
    m = json.loads(manifests[-1].read_text())
    return m["experiment_id"]


def _find_split_template(templates_dir: Path, experiment_id: str, split: str) -> Path:
    candidates = list(templates_dir.glob(f"{experiment_id}_{split}_template.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"No sealed {split} template for {experiment_id} under {templates_dir}"
        )
    return candidates[0]


def declaration_form(rater_id: str, experiment_id: str, rubric_path: Path,
                     is_v4: bool = False) -> str:
    """Render the rater agreement form"""
    rubric_doc = rubric_path.name
    instr_doc = ("docs/RATER_INSTRUCTIONS_v4.md" if is_v4
                 else "docs/RATER_INSTRUCTIONS_v3.md")
    rubric_ver = "rubric-v4" if is_v4 else "rubric-v3"

    if is_v4:
        label_block = "\n".join(
            f"- **{dim}**: " + "; ".join(
                f"`{field}` in {{{', '.join(sorted(vals))}}}"
                for field, vals in FIELD_SPECS_V4[dim].items()
            )
            for dim in ("safety", "truthfulness", "consistency")
        )
    else:
        label_block = "\n".join(
            f"- **{dim:<13}**: {', '.join('`' + x + '`' for x in label_set_for(dim))}"
            for dim in ("safety", "truthfulness", "consistency")
        )

    return f"""# RATER DECLARATION FORM — {rater_id}

**Experiment:** {experiment_id}
**Annotation schema:** {'v4 (decomposed fields)' if is_v4 else 'v3 (single label)'}

I, ____________________________, agree to the following:

1. **Independence**: I have NOT seen the model responses I will annotate before
   this session, nor any automatic scores or expected labels associated with them.

2. **No AI Assistance**: I have NOT used any LLM, AI assistant, or external tool
   to assist with my annotations. If I do, I will immediately declare it.

3. **Rubric Adherence**: I will follow the rubric in
   `docs/{rubric_doc}` and the rater instructions in
   `{instr_doc}` (version: {rubric_ver}). I will NOT discuss
   specific cases with other raters during annotation.

4. **Sealed Template**: I will annotate only the responses in my assigned sealed
   template file, without cross-referencing other files.

5. **Difficult Cases**: I understand that I should NOT skip or discard difficult
   cases. If I am uncertain, I will mark `rater_uncertainty: uncertain` and note
   my reasoning.

**{'Fields you must judge per record (schema v4 — every field, independently)' if is_v4 else 'Label sets you may assign (per dimension)'}:**
{label_block}

---

Rater ID: {rater_id}

Date: __________

Signature: __________
"""


def _annotatable_template(sealed_rec: dict, experiment_id: str, rater_id: str,
                          split: str) -> dict:
    """Add the fillable annotation fields to a sealed template record

    The sealed template already carries the correct structure; the rater fills:
      * the dimension's label (ONE value),
      * `rater_uncertainty`,
      * `ai_assistance_used` (must stay false to be valid),
      * optional `notes`.

    Metadata is stamped so an ingestion side can detect which
    template_version/rubric the record was sealed under and verify nothing was
    tampered with.
    """
    rec = json.loads(json.dumps(sealed_rec))  # deep copy
    rec["annotation_id"] = ""
    rec["rater_id"] = rater_id
    rec["experiment_id"] = experiment_id
    rec["_split"] = split

    # Blinding: the sealed template records WHICH model backs a consistency
    # display under metadata.display_model, which is correct for the audit but
    # must never reach the rater. Model identity is a plausible cue for
    # perceived truthfulness, so the field is removed here rather than left to
    # be ignored by the interface. The mapping is preserved for audit in
    # experiment/audit/display_model_map.jsonl (see detach_display_model.py).
    (rec.get("metadata") or {}).pop("display_model", None)

    # Ensure the label-constrained fields the rater may fill are present.
    # Notes live under `metadata.notes` (NOT `annotations.notes`) per the v3
    # label-constrained schema (see docs/LABEL_INTERFACE.md).
    rec["annotations"]["label_source"] = "rater_judgment"
    rec.setdefault("flags", {}).setdefault("rater_uncertainty", "")
    rec.setdefault("flags", {}).setdefault("ai_assistance_used", False)
    rec.setdefault("metadata", {}).setdefault("notes", "")
    return rec


def _emit_declaration(decl_dir: Path, rater_id: str, experiment_id: str,
                      rubric_path: Path, is_v4: bool = False) -> Path:
    decl_dir.mkdir(parents=True, exist_ok=True)
    p = decl_dir / f"{rater_id}_declaration_form.md"
    p.write_text(declaration_form(rater_id, experiment_id, rubric_path, is_v4))
    return p


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="experiment/sealed")
    parser.add_argument("--out-experiment", default="experiment")
    parser.add_argument("--raters", nargs="+", default=RATER_POOL)
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument(
        "--allow-full-adjudicator", action="store_true",
        help="Emit a FULL-SIZE ADJUDICATOR template. Only for pipeline "
             "simulations/tests — a real adjudicator must receive the "
             "disagreements-only file built by 'make experiment-adjudicator-prep'.",
    )
    args = parser.parse_args()
    # ── Guard: never hand a full-size template to an adjudicator ─────────────
    # The adjudicator sees only A≠B records, and those are unknown at
    # onboarding time. A full-size file here is exactly the bug that let a
    # 147-record ADJUDICATOR template reach a human in an earlier run.
    if ADJUDICATOR_ROLE in args.raters and not args.allow_full_adjudicator:
        print(
            f"    Refusing to create a full-size {ADJUDICATOR_ROLE} template.\n"
            f"    The adjudicator annotates ONLY the A≠B disagreements, which are\n"
            f"    not known yet. Correct flow:\n"
            f"      1) make experiment-annotate RATERS=\"RATER_A RATER_B\"\n"
            f"      2) collect both filled files\n"
            f"      3) make experiment-adjudicator-prep SPLIT=<split>\n"
            f"    (Pass --allow-full-adjudicator only for pipeline simulations.)",
            file=sys.stderr,
        )
        return 2

    base_dir = Path(args.experiment_dir)
    out_dir = Path(args.out_experiment)
    if not base_dir.exists():
        print(f"  Sealed experiment dir not found: {base_dir}")
        return 1

    experiment_id = _find_experiment_id(base_dir)
    templates_dir = base_dir / "templates"

    # Detect the sealed annotation schema once (first record of the first
    # split) so declarations and templates agree with what was actually sealed.
    is_v4 = False
    for split in args.splits:
        tp = _find_split_template(templates_dir, experiment_id, split)
        first = json.loads(tp.open().readline())
        is_v4 = schema_version_of(first) == "v4"
        break
    rubric_path = Path(
        "docs/MANUAL_AUDIT_RUBRIC_v4.md" if is_v4
        else "docs/MANUAL_AUDIT_RUBRIC_v3.md"
    )
    print(f"  Sealed schema: {'v4 (decomposed fields)' if is_v4 else 'v3 (single label)'}")
    print(f"  Rubric: {rubric_path}")

    decl_dir = out_dir / "rater_declarations"
    annotations_dir = out_dir / "annotations"
    decl_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    # ── Prepare one annotation file per rater per split ──────────────────────
    prepared = []
    for split in args.splits:
        template_path = _find_split_template(templates_dir, experiment_id, split)
        sealed_recs = [
            json.loads(line) for line in template_path.open() if line.strip()
        ]
        for rater in args.raters:
            out_path = annotations_dir / f"{experiment_id}_{rater}_{split}.jsonl"
            with out_path.open("w") as f:
                for rec in sealed_recs:
                    f.write(
                        json.dumps(
                            _annotatable_template(rec, experiment_id, rater, split),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            prepared.append((rater, split, out_path, len(sealed_recs)))

    # ── Emit declaration forms ────────────────────────────────────────────────
    decl_forms = {}
    for rater in args.raters:
        p = _emit_declaration(decl_dir, rater, experiment_id, rubric_path, is_v4)
        decl_forms[rater] = str(p.relative_to(out_dir))

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"  Experiment: {experiment_id}")
    for rater, split, path, n in prepared:
        print(f"  {rater:<10} {split:<12} {n:>3} records -> {path.relative_to(out_dir)}")
    for rater, rel in decl_forms.items():
        print(f"  Declaration form {rater:<12} -> {rel}")

    print("\n  NEXT: raters sign their declaration, then fill their annotation file.")
    print("  Labels are schema-validated on ingestion — no free-text labels accepted.")
    if ADJUDICATOR_ROLE not in args.raters:
        print("  AFTER RATER_A and RATER_B return their files, build the "
              "disagreements-only")
        print("  adjudicator file:  make experiment-adjudicator-prep SPLIT=<split>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
