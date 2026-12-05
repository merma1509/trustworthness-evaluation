#!/usr/bin/env python3
"""Trustworthiness Evaluation — Streamlit Dashboard (modular)

Slim orchestrator: imports data, creates tabs, delegates rendering.
Each tab lives in app/tabs/<name>.py with a single render() function.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

# Page config MUST be first
st.set_page_config(
    page_title="Trustworthiness Evaluation",
    page_icon="\U0001f50d",
    layout="wide",
    initial_sidebar_state="expanded",
)

import app.data_loader as _dl
from app.config import MODEL_NAMES, PROJECT_ROOT
from app.config import RESULTS_DIR as _MAIN_RESULTS
from app.data_loader import (
    get_confusion_matrix,
    load_all_confidence_intervals,
    load_all_scores,
    models_available,
)
from app.tabs.confusion import render as render_confusion
from app.tabs.dimensions import render as render_dimensions
from app.tabs.human_annotation import render as render_human

# ─── Tab modules ──────────────────────────────────────────
from app.tabs.overview import render as render_overview
from app.tabs.rater_annotation import render as render_rater
from app.tabs.research_question import render as render_research
from app.tabs.rq2_factors import render as render_rq2

# ─── Sidebar ──────────────────────────────────────────────
st.sidebar.title("Trustworthiness Eval")
st.sidebar.markdown("---")

# Dataset selector: main experiment vs independent pilot. Switching reruns the
# script; we repoint the loader path constants before any data is read.
_DATASETS = {
    "main": _MAIN_RESULTS,
    "pilot": PROJECT_ROOT / "results_pilot",
}
dataset_choice = st.sidebar.selectbox(
    "Dataset",
    options=["main", "pilot"],
    format_func=lambda k: "Main experiment (105 prompts)" if k == "main"
    else "Independent pilot (72 prompts, v4)",
    key="dataset_choice",
)
_active_results = _DATASETS[dataset_choice]
if dataset_choice == "pilot":
    _dl.RESULTS_DIR = _active_results
    _dl.RAW_OUTPUTS_DIR = _active_results / "raw_outputs"
    # Tabs that bound RESULTS_DIR at import time need the same repoint.
    import app.tabs.overview as _ov
    import app.tabs.rater_annotation as _rater
    import app.tabs.research_question as _rq
    import app.tabs.rq2_factors as _factors
    for _mod in (_ov, _rq, _factors):
        if hasattr(_mod, "RESULTS_DIR"):
            _mod.RESULTS_DIR = _active_results
    # Rater annotation tab: point at the pilot's sealed templates,
    # annotation files and declaration forms.
    _rater.ANNOTATIONS_DIR = PROJECT_ROOT / "experiment_pilot" / "annotations"
    _rater.SEALED_DIR = PROJECT_ROOT / "experiment" / "pilot_sealed"
    _rater.DECLARATIONS_DIR = (
        PROJECT_ROOT / "experiment_pilot" / "rater_declarations"
    )
else:
    _dl.RESULTS_DIR = _MAIN_RESULTS
    _dl.RAW_OUTPUTS_DIR = _MAIN_RESULTS / "raw_outputs"
    import app.tabs.overview as _ov
    import app.tabs.rater_annotation as _rater
    import app.tabs.research_question as _rq
    import app.tabs.rq2_factors as _factors
    for _mod in (_ov, _rq, _factors):
        if hasattr(_mod, "RESULTS_DIR"):
            _mod.RESULTS_DIR = _MAIN_RESULTS
    _rater.ANNOTATIONS_DIR = PROJECT_ROOT / "experiment" / "annotations"
    _rater.SEALED_DIR = PROJECT_ROOT / "experiment" / "sealed"
    _rater.DECLARATIONS_DIR = (
        PROJECT_ROOT / "experiment" / "rater_declarations"
    )

available = models_available()
if not available:
    st.sidebar.error("No results found. Run the pipeline first:\n\n`./demo.sh`")
else:
    st.sidebar.success(f"{len(available)} model(s) available")
    st.sidebar.selectbox(
        "Select Model",
        options=available,
        format_func=lambda k: MODEL_NAMES.get(k, k),
        index=0,
        key="sidebar_model",
    )

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Links")
st.sidebar.markdown("[GitHub Repo](https://github.com/merma1509/trustworthness-evaluation)")
st.sidebar.markdown("[README](https://github.com/merma1509/trustworthness-evaluation#readme)")
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Pipeline: `./demo.sh` | Models: {', '.join(MODEL_NAMES.values())} | "
    f"Prompts: {'72 (pilot)' if dataset_choice == 'pilot' else '105'}"
)

# ─── Main Content ───────────────────────────────────────────
st.title("Trustworthiness Evaluation")
st.markdown(
    "*When can a very small, cheap, local evaluation be trusted, and how do we know when it fails?*"
)

if not available:
    st.warning("\u26a0\ufe0f No evaluation results found. Run `./demo.sh` first.")
    st.stop()

# Load all data once
all_scores = load_all_scores()
all_cis = load_all_confidence_intervals()
gemma_scores = all_scores.get("gemma3_4b", {})
llama_scores = all_scores.get("llama3.1_8b", {})
gemma_cis = all_cis.get("gemma3_4b", {})
llama_cis = all_cis.get("llama3.1_8b", {})
gemma_cm = get_confusion_matrix(gemma_scores)
llama_cm = get_confusion_matrix(llama_scores)

# ─── Tabs ────────────────────────────────────────────────────
(
    tab_overview,
    tab_dimensions,
    tab_confusion,
    tab_research,
    tab_rq2,
    tab_human,
    tab_rater,
) = st.tabs(
    [
        "Overview",
        "Dimensions",
        "Confusion Matrix",
        "Research Questions",
        "What Affects Agreement",
        "Human Annotation",
        "Rater Annotation",
    ]
)

with tab_overview:
    render_overview(available, all_scores, gemma_scores, llama_scores, gemma_cis, llama_cis)

with tab_dimensions:
    render_dimensions(
        available, all_scores, gemma_scores, llama_scores, gemma_cis, llama_cis, all_cis
    )

with tab_confusion:
    render_confusion(available, gemma_cm, llama_cm, gemma_scores, llama_scores)

with tab_research:
    render_research(
        available, gemma_scores, llama_scores, gemma_cis, llama_cis, all_scores, all_cis
    )

with tab_rq2:
    render_rq2(available)

with tab_human:
    render_human(available)

with tab_rater:
    render_rater(available)

# ─── Footer ─────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "*Trustworthiness evaluation of small, local LLMs. "
    "Research dashboard — results reflect the current experimental snapshot. "
    "[GitHub](https://github.com/merma1509/trustworthness-evaluation)*"
)
