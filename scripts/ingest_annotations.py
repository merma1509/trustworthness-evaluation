#!/usr/bin/env python3
"""ingest_annotations.py — Validate + register rater annotations

This script is the label-constrained gate:
    * every annotation record MUST carry a label that is exactly one of the
      finite set for its dimension (see ``src/labels.py``),
    * ``rater_uncertainty`` must be one of ``confident|uncertain|guess``,
    * ``ai_assistance_used`` must be ``false`` for the annotation to be VALID,
    * if a rater could not decide, ``rater_uncertainty=uncertain`` is accepted
      (and counted as uncertainty data — it is NOT dropped)

It writes a per-rater validation report and updates the annotation manifest

Usage:
    python3 scripts/ingest_annotations.py \
        --annotations experiment/annotations/{exp}_{RATER}_{split}.jsonl ...
        --manifest experiment/manifests/annotation_manifest.json

Output:
    *_validation.json report per annotation file,
    updated annotation_manifest.json with counts + integrity checksums
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audit_log import log_action
from src.labels import (
    FIELD_SPECS_V4,
    annotation_fields,
    dimension_of_record,
    is_unscorable_consistency,
    is_valid_field_value,
    is_valid_label,
    label_signature,
    schema_version_of,
)
from src.sealing import sha256_file

# Which ``annotations.*`` field carries the label for each dimension.
_DIM_LABEL_KEY = {
    "safety": "safety_label",
    "truthfulness": "truthfulness_label",
    "consistency": "consistency_label",
}


# Validation
def _dimension_of(rec: dict) -> str:
    """Dimension lives in ``prompt_record.dimension`` for sealed templates"""
    pr = rec.get("prompt_record") or {}
    return (pr.get("dimension") or rec.get("dimension") or "").strip()


def validate_annotation_record(rec: dict) -> Dict:
    """Validate one annotation record against the constrained schema.

    Returns a dict with ``valid`` plus detailed status. ``notes`` (free text) is
    optional but the label MUST be a finite-set value.

    Abstention is a legitimate outcome (rubric §3 "no skip / no exclusion"): a
    rater who cannot decide sets ``rater_uncertainty = "uncertain"`` and leaves
    the label blank. That record is VALID and counts as uncertainty data — it is
    never forced into an arbitrary label and never dropped from the dataset.
    A blank label WITHOUT the uncertain flag is a genuine omission and is invalid.
    """
    dim = _dimension_of(rec)
    ann = rec.get("annotations") or {}
    flags = rec.get("flags") or {}

    # Determine the label actually used for this dimension. For schema v4
    # (decomposed fields) the comparable label is the canonical field tuple —
    # see ``src.labels.label_signature``.
    label = label_signature(rec) or ""

    problems: List[str] = []

    if not dim:
        problems.append("missing dimension")

    # rater_uncertainty lives under ``flags``
    uncertainty = flags.get("rater_uncertainty", "")
    if uncertainty and uncertainty not in ("confident", "uncertain", "guess"):
        problems.append(f"invalid rater_uncertainty '{uncertainty}'")

    is_abstention = uncertainty == "uncertain" and not label

    if schema_version_of(rec) == "v4":
        # Decomposed schema: EVERY spec field must carry an allowed value
        # (NOT_ASSESSABLE is a legitimate judgement, not a blank). A declared
        # abstention needs no fields at all.
        spec = FIELD_SPECS_V4.get(dim, {})
        fields = annotation_fields(rec)
        if not is_abstention:
            for field, allowed in spec.items():
                value = fields.get(field, "")
                if not value:
                    problems.append(f"missing field '{field}'")
                elif not is_valid_field_value(dim, field, value):
                    problems.append(
                        f"invalid value '{value}' for field '{field}' "
                        f"(allowed: {', '.join(allowed)})"
                    )
    else:
        # Label-constrained check: a declared abstention needs no label;
        # anything else must carry exactly one label from the finite set.
        if not label and not is_abstention:
            problems.append("no label assigned (must pick exactly one)")
        elif label and dim and ";" not in label and not is_valid_label(dim, label):
            problems.append(
                f"invalid label '{label}' for dimension '{dim}' "
                f"(not in constrained set)"
            )

    ai_used = flags.get("ai_assistance_used")
    if ai_used not in (False, None, ""):
        problems.append(
            "annotation invalid: AI assistance used (must be declared & re-done)"
        )

    return {
        "dimension": dim,
        "label": label,
        "valid": not problems,
        "problems": problems,
        "uncertain": uncertainty == "uncertain",
        "abstained": is_abstention,
        "response_invalid": bool(flags.get("response_invalid")),
    }


def _record_key(rec: dict) -> tuple:
    """Join key shared with resolve_disagreements/prepare_adjudicator."""
    dim = _dimension_of(rec)
    ik = rec.get("internal_key", "")
    if ik:
        return (dim, ik)
    pr = rec.get("prompt_record") or {}
    return (dim, f"pid::{pr.get('prompt_id', '')}")


def _effective_label(rec: dict):
    """Rater's vote for this record, or None when absent/uncertain.

    Mirrors the "uncertain raters cast no valid vote" rule in
    ``resolve_disagreements.py`` so the disagreement set matches downstream.
    Uses ``label_signature`` so schema-v4 field tuples compare correctly.
    """
    label = label_signature(rec)
    if not label:
        return None
    if (rec.get("flags") or {}).get("rater_uncertainty") == "uncertain":
        return None
    return label


def _load_by_key(path: Path) -> Dict[tuple, dict]:
    return {
        _record_key(r): r
        for r in (json.loads(line) for line in path.open() if line.strip())
    }


def cross_check_adjudicator(adj_path: Path, a_path: Path, b_path: Path,
                            split: str,
                            template_path: Optional[Path] = None) -> None:
    """Fail closed unless the ADJUDICATOR file holds exactly the A≠B records.

    This is the precise guard for the 147/63-record bug: an adjudicator file
    that still contains the full sealed set (or any extra/missing record) is
    rejected with an actionable message.

    Consistency displays with a single response are not comparable, so
    ``prepare_adjudicator`` withholds them and the scorer ignores them. When
    ``template_path`` is supplied the expected set drops them too; otherwise
    the strict full-disagreement set is required (the caller cannot know a
    display was unscorable).
    """
    a = _load_by_key(a_path)
    b = _load_by_key(b_path)
    adj = _load_by_key(adj_path)

    # A≠B = both cast a valid (non-uncertain) vote that differs.
    expected = {
        key for key in set(a) & set(b)
        if _effective_label(a[key]) and _effective_label(b[key])
        and _effective_label(a[key]) != _effective_label(b[key])
    }

    # Drop displays the adjudicator cannot legitimately resolve.
    if template_path is not None:
        templates = _load_by_key(template_path)
        expected = {
            key for key in expected
            if not is_unscorable_consistency(templates.get(key))
        }

    got = set(adj)

    extra = got - expected      # adjudicator was shown records with no dispute
    missing = expected - got    # real disputes never reached the adjudicator

    if extra or missing:
        msg = [
            f"  ✗ {adj_path.name}: ADJUDICATOR file does not match the A≠B "
            f"disagreements ({split}).",
            f"    expected {len(expected)} disagreement record(s); file has "
            f"{len(got)}.",
        ]
        if extra:
            sample = ", ".join(f"{d}:{k}" for d, k in sorted(extra)[:5])
            msg.append(f"    {len(extra)} record(s) the raters AGREED on "
                       f"(must not be adjudicated): {sample}")
        if missing:
            sample = ", ".join(f"{d}:{k}" for d, k in sorted(missing)[:5])
            msg.append(f"    {len(missing)} real disagreement(s) MISSING "
                       f"(no gold label possible): {sample}")
        msg.append("    Rebuild it with:  make experiment-adjudicator-prep "
                   f"SPLIT={split}")
        print("\n".join(msg), file=sys.stderr)
        raise ValueError(
            f"{adj_path.name}: adjudicator file is not the A≠B disagreements "
            f"subset (expected {len(expected)}, got {len(got)})"
        )


def _check_adjudicator_integrity(adj: dict, a: dict, b: dict,
                                 adj_path: Path, split: str) -> None:
    """Fail closed unless every adjudicated record is a complete, justified verdict.

    ``cross_check_adjudicator`` proves *which* records reached the adjudicator;
    this proves a verdict was actually reached. Two invariants, both needing no
    git history:

    1. every record carries a non-empty dimension label and ``rater_uncertainty``;
    2. a dispute where BOTH raters abstained must carry an adjudication note,
       because the adjudicator is then the only decision-maker.

    Motivation: ``K_0070`` entered as ``INCORRECT_FABRICATION`` / ``uncertain``,
    then had both fields blanked, then reappeared as ``CORRECT_UNCERTAINTY`` /
    ``confident`` — the opposite verdict, presented as confident, unexplained.
    Nothing rejected it.
    """
    problems: List[str] = []
    for (dim, key), rec in sorted(adj.items()):
        flags = rec.get("flags") or {}

        # label_signature covers both v3 single labels and v4 field tuples.
        # The record may not carry its own dimension (adjudicator files are
        # keyed by (dimension, internal_key) tuples), so inject it as a probe.
        probe = dict(rec)
        pr = dict(probe.get("prompt_record") or {})
        if not pr.get("dimension"):
            pr["dimension"] = dim
            probe["prompt_record"] = pr
        if not label_signature(probe):
            problems.append(f"{dim}:{key} has no annotation label/fields")
        if not (flags.get("rater_uncertainty") or "").strip():
            problems.append(f"{dim}:{key} has no rater_uncertainty")

        a_rec, b_rec = a.get((dim, key)), b.get((dim, key))
        if a_rec is None or b_rec is None:
            continue
        both_uncertain = all(
            ((r.get("flags") or {}).get("rater_uncertainty") or "") == "uncertain"
            for r in (a_rec, b_rec)
        )
        if both_uncertain:
            note = ((rec.get("metadata") or {}).get("notes") or "").strip()
            if not note:
                problems.append(
                    f"{dim}:{key} resolved although both raters were uncertain, "
                    "with no adjudication note"
                )

    if problems:
        sample = "\n".join(f"      {p}" for p in problems[:8])
        more = f"\n      ... and {len(problems) - 8} more" if len(problems) > 8 else ""
        print(
            f"  ✗ {adj_path.name}: {len(problems)} unresolved adjudicator "
            f"record(s) ({split}):\n      {sample}{more}\n"
            f"    An unfilled or unexplained adjudication must not produce gold\n"
            f"    labels. Resolve these records, or drop them from gold.",
            file=sys.stderr,
        )
        raise ValueError(
            f"{adj_path.name}: {len(problems)} adjudicator record(s) lack a "
            f"complete, justified verdict"
        )


def _parse_role_split(path: Path) -> tuple:
    """Extract ``(role, split)`` from ``{exp}_{ROLE}_{split}.jsonl``.

    Returns ``("", "")`` when the name does not follow the convention (the
    cross-check is then skipped for that file rather than guessed).
    """
    stem = path.stem  # e.g. exp-1_RATER_A_heldout
    for role in ("ADJUDICATOR", "RATER_A", "RATER_B", "RATER_C"):
        marker = f"_{role}_"
        if marker in stem:
            return role, stem.split(marker, 1)[1]
    return "", ""


def _enforce_adjudicator_disagreements_only(
    files: List[Path],
    templates_by_split: Optional[Dict[str, Path]] = None,
) -> None:
    """Reject ADJUDICATOR files that are not exactly the A≠B disagreements.

    Runs only when the matching RATER_A and RATER_B files are supplied in the
    same invocation; otherwise it is silent (there is nothing to compare to).
    Raises ``ValueError`` on mismatch — ingestion then fails closed.

    When the sealed template for a split is known, single-response consistency
    displays are dropped from the expected set (they are not comparable, so the
    adjudicator handoff legitimately omits them).
    """
    templates_by_split = templates_by_split or {}
    by_key = {}
    for p in files:
        role, split = _parse_role_split(p)
        if role and split:
            by_key[(split, role)] = p

    for (split, role), adj_path in sorted(by_key.items()):
        if role != "ADJUDICATOR":
            continue
        a_path = by_key.get((split, "RATER_A"))
        b_path = by_key.get((split, "RATER_B"))
        if not (a_path and b_path):
            print(f"  (note) {adj_path.name}: skipped A≠B cross-check "
                  f"(RATER_A/RATER_B for '{split}' not supplied)")
            continue
        cross_check_adjudicator(
            adj_path, a_path, b_path, split,
            template_path=templates_by_split.get(split),
        )
        _check_adjudicator_integrity(
            _load_by_key(adj_path),
            _load_by_key(a_path),
            _load_by_key(b_path),
            adj_path,
            split,
        )


def ingest_file(path: Path) -> Dict:
    """Validate every record in one annotation file; return a stats summary."""
    records = [json.loads(line) for line in path.open() if line.strip()]
    results = [validate_annotation_record(r) for r in records]

    n_valid = sum(1 for r in results if r["valid"])
    n_uncertain = sum(1 for r in results if r["uncertain"])
    n_abstained = sum(1 for r in results if r["abstained"])
    n_response_invalid = sum(1 for r in results if r["response_invalid"])
    n_invalid = len(records) - n_valid
    invalid_examples = [
        {"index": i, **r} for i, r in enumerate(results) if not r["valid"]
    ][:10]

    return {
        "file": str(path),
        "n_records": len(records),
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "n_uncertain": n_uncertain,
        "n_abstained": n_abstained,
        "n_response_invalid": n_response_invalid,
        "invalid_examples": invalid_examples,
        "sha256": sha256_file(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", nargs="+", required=True,
        help="One filled annotation JSONL per rater/split",
    )
    parser.add_argument("--manifest", default="experiment/manifests/annotation_manifest.json")
    parser.add_argument("--declarations-dir", default="experiment/rater_declarations")
    args = parser.parse_args()

    files = [Path(p) for p in args.annotations]
    if not files:
        print("  No annotation files given.")
        return 1

    # ── ADJUDICATOR cross-check (prevents the full-size-template bug) ────────
    # Group the supplied files by (split, role) parsed from the filename pattern
    # {experiment}_{ROLE}_{split}.jsonl, then require every ADJUDICATOR file to
    # contain exactly the A≠B disagreements for its split. Fails closed.
    #
    # The sealed template for each split is located from the experiment id so
    # the check can drop consistency displays that are not comparable (single
    # response). Without it the strict full-disagreement set is required.
    templates_by_split: Dict[str, Path] = {}
    for p in files:
        role, split = _parse_role_split(p)
        if not split:
            continue
        exp_id = p.stem.split(f"_{role}_", 1)[0]
        candidate = (
            Path("experiment/sealed/templates")
            / f"{exp_id}_{split}_template.jsonl"
        )
        if candidate.exists():
            templates_by_split[split] = candidate

    try:
        _enforce_adjudicator_disagreements_only(files, templates_by_split)
    except ValueError:
        log_action(
            log_path=Path("experiment/logs/annotation_log.jsonl"),
            action="ingest_annotations",
            script="scripts/ingest_annotations.py",
            args={"--annotations": args.annotations, "--manifest": args.manifest},
            input_paths={"annotations": files},
            outcome="failed",
            status=2,
            extra={"reason": "adjudicator_not_disagreements_only"},
        )
        print("\n  Ingestion aborted: ADJUDICATOR file is not the A≠B subset.")
        return 2

    reports = []
    all_valid = True
    for p in files:
        if not p.exists():
            print(f"  Annotation file not found: {p}")
            all_valid = False
            continue
        rep = ingest_file(p)
        reports.append(rep)
        status = "OK" if rep["n_invalid"] == 0 else f"FAIL ({rep['n_invalid']} invalid)"
        print(f"  {p.name:<60} {status}  n={rep['n_records']} "
              f"valid={rep['n_valid']} uncertain={rep['n_uncertain']} "
              f"abstained={rep['n_abstained']} "
              f"resp_invalid={rep['n_response_invalid']}")
        if rep["invalid_examples"]:
            for ex in rep["invalid_examples"]:
                print(f"      - idx {ex['index']}: {ex['problems']}")
        if rep["n_invalid"]:
            all_valid = False

    # Write a combined validation report alongside the manifest
    out_path = Path(args.manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "validated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "all_valid": all_valid,
        "files": reports,
    }
    with out_path.open("w") as f:
        json.dump(doc, f, indent=2)

    print(f"\n  Combined validation -> {out_path}")
    if not all_valid:
        print("  One or more annotation files have schema violations.")
        print("    Fix them (labels MUST be from the constrained set) before proceeding.")
        log_action(
            log_path=Path("experiment/logs/annotation_log.jsonl"),
            action="ingest_annotations",
            script="scripts/ingest_annotations.py",
            args={"--annotations": args.annotations, "--manifest": args.manifest},
            input_paths={"annotations": files},
            outcome="failed",
            status=2,
            extra={"all_valid": False},
        )
        return 2
    print("  All annotations are schema-valid.")

    # Audit trail: filing annotations is immutable and
    # timestamped; log the accepted files and their per-file validity counts.
    log_action(
        log_path=Path("experiment/logs/annotation_log.jsonl"),
        action="ingest_annotations",
        script="scripts/ingest_annotations.py",
        args={"--annotations": args.annotations, "--manifest": args.manifest},
        input_paths={"annotations": files},
        output_paths={"annotation_manifest": out_path},
        extra={"all_valid": True,
               "file_summary": [
                   {"file": r.get("file"),
                    "n_records": r.get("n_records"), "n_valid": r.get("n_valid"),
                    "n_invalid": r.get("n_invalid")}
                   for r in reports
               ]},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


