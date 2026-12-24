#!/usr/bin/env python3
"""Day 6: Side-by-Side Comparison Arena UI (Streamlit).

Tab 1 — Live Arena:
  Ask any question against System A (Hybrid RAG) and System B (MeMo) side-by-side.
  Inspect retrieved chunks + RRF/vector/BM25 scores (left), live Executive <-> Memory
  3-stage interview transcript (right), and split latency/round-trip/token strip below.

Tab 2 — Benchmark Dashboard:
  Interactive Plotly charts comparing RAG vs. MeMo across all 4 evaluation dimensions
  from Day 5's saved results (`evaluation/results/*.json`), plus a filterable
  question-by-question explorer.

Run:
  streamlit run app/ui.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.data_helpers import (  # noqa: E402
    PRESET_QUESTIONS,
    build_comparison_rows,
    filter_comparison_rows,
    load_eval_results,
)
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT_DIR / ".env")

RAG_COLOR = "#2563EB"   # Crisp royal blue
MEMO_COLOR = "#EA580C"  # Warm ember orange
MUTED_COLOR = "#64748B"

st.set_page_config(
    page_title="MeMo vs. RAG — AI Systems Arena",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling for cards and metric badges
st.markdown(
    """
    <style>
      .system-card {
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        border: 1px solid rgba(148, 163, 184, 0.25);
      }
      .rag-header { border-left: 5px solid #2563EB; padding-left: 10px; }
      .memo-header { border-left: 5px solid #EA580C; padding-left: 10px; }
      .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
      }
      .badge-blue { background: rgba(37, 99, 235, 0.14); color: #2563EB; }
      .badge-orange { background: rgba(234, 88, 12, 0.14); color: #EA580C; }
      .badge-green { background: rgba(22, 163, 74, 0.14); color: #15803D; }
      .badge-red { background: rgba(220, 38, 38, 0.14); color: #B91C1C; }
      .badge-slate { background: rgba(100, 116, 139, 0.14); color: #475569; }
      .turn-box {
        border-left: 3px solid #EA580C;
        padding: 8px 12px;
        margin: 8px 0;
        border-radius: 4px;
        background: rgba(234, 88, 12, 0.05);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading RAG Hybrid Index (ChromaDB + BM25)...")
def get_rag_pipeline(collection: str):
    from rag_pipeline.query_rag import HybridRAGPipeline

    return HybridRAGPipeline(collection=collection)


@st.cache_resource(show_spinner=False)
def get_memo_pipeline(ollama_host: str, model_name: str):
    from memo_pipeline.query_memo import MeMoPipeline

    return MeMoPipeline(ollama_host=ollama_host, memory_model_name=model_name)


def _bar_chart(
    title: str,
    categories: list[str],
    rag_vals: list[float],
    memo_vals: list[float],
    y_title: str = "Score (%)",
    y_range: list[float] | None = None,
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(
                name="System A: Hybrid RAG",
                x=categories,
                y=rag_vals,
                marker_color=RAG_COLOR,
                text=[f"{v:.1f}" for v in rag_vals],
                textposition="outside",
            ),
            go.Bar(
                name="System B: MeMo (1.5B)",
                x=categories,
                y=memo_vals,
                marker_color=MEMO_COLOR,
                text=[f"{v:.1f}" for v in memo_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        title=title,
        barmode="group",
        yaxis_title=y_title,
        yaxis=dict(range=y_range) if y_range else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=30, r=20, t=60, b=40),
        height=340,
    )
    return fig


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown("## ⚖️ MeMo vs. RAG")
        st.caption("HeliosGrid Systems • 38-doc synthetic wiki • Same Executive LLM")
        st.divider()

        st.markdown("### Live Arena Controls")
        rag_collection = st.radio(
            "RAG Index Snapshot",
            options=["baseline", "updated", "noisy"],
            index=0,
            help="`updated` = freshness docs; `noisy` = 38 real + 220 adversarial distractor docs.",
        )
        rag_strategy = st.radio(
            "RAG Strategy",
            options=["single_pass", "iterative"],
            index=0,
            help="`iterative` gives RAG the same 3-stage loop budget as MeMo!",
        )
        rag_top_k = st.slider("RAG `top_k` chunks", min_value=3, max_value=10, value=5)
        memo_stages = st.slider("MeMo max interview stages", min_value=1, max_value=3, value=3)
        memo_strategy = st.radio(
            "MeMo Strategy",
            options=["standard", "consensus"],
            index=1,
            help="`consensus` asks 3 paraphrased probes per stage (`63.3%` MH on 3B without retraining!).",
        )

        exec_model = os.getenv("PRIMARY_MODEL", "gemini-4-hydrogen")
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        memo_model = st.text_input(
            "Local Ollama MeMo Tag",
            value=os.getenv("MEMO_MODEL_NAME", "memo-model"),
            help="Use `memo-model` (1.5B) or `memo-model-3b` (3B v2).",
        ).strip() or "memo-model"

        st.divider()
        st.markdown("### Active Runtime Config")
        st.markdown(f"- **Executive LLM:** `{exec_model}`")
        st.markdown(f"- **Backup Model:** `{os.getenv('BACKUP_MODEL', 'gemini-3.5-flash-lite')}`")
        st.markdown(f"- **Ollama Host:** `{ollama_host}`")
        st.caption("Tip: Set `$env:PRIMARY_MODEL='gemini-3.5-flash-lite'` before launching Streamlit for snappy live turns.")

    return {
        "rag_collection": rag_collection,
        "rag_strategy": rag_strategy,
        "rag_top_k": rag_top_k,
        "memo_stages": memo_stages,
        "memo_strategy": memo_strategy,
        "ollama_host": ollama_host,
        "memo_model": memo_model,
    }


def _render_live_arena(cfg: dict[str, Any]) -> None:
    st.markdown("### Ask Both Architectures Side-by-Side")

    if "arena_question" not in st.session_state:
        st.session_state["arena_question"] = PRESET_QUESTIONS[1][1]

    # Quick-pick preset buttons
    cols = st.columns(len(PRESET_QUESTIONS))
    for col, (label, q_text, _col_hint) in zip(cols, PRESET_QUESTIONS):
        if col.button(label, width="stretch", key=f"preset_{label}"):
            st.session_state["arena_question"] = q_text

    question = st.text_input(
        "Your Question",
        key="arena_question",
        placeholder="Ask about HeliosGrid teams, projects, incidents, architecture, or policies...",
    )

    run_col, tip_col = st.columns([1.2, 3.8])
    run_clicked = run_col.button("⚔️ Run Both Systems Live", type="primary", width="stretch")
    tip_col.caption(
        "Left queries ChromaDB + BM25 (RRF) → Executive LLM. "
        "Right runs the 3-stage Executive ↔ Ollama `memo-model` interview loop (no vector DB)."
    )

    if run_clicked and question.strip():
        rag_res = None
        memo_res = None
        rag_err = None
        memo_err = None

        left_status, right_status = st.columns(2)
        with left_status:
            with st.spinner(f"Running Hybrid RAG (`{cfg['rag_collection']}`, `{cfg['rag_strategy']}`, top_k={cfg['rag_top_k']})..."):
                try:
                    if cfg["rag_strategy"] == "iterative":
                        from rag_pipeline.query_rag_iterative import IterativeRAGPipeline

                        iter_pipe = IterativeRAGPipeline(
                            collection=cfg["rag_collection"],
                            base_rag=get_rag_pipeline(cfg["rag_collection"]),
                        )
                        rag_res = iter_pipe.query(question.strip(), top_k=cfg["rag_top_k"], max_stages=cfg["memo_stages"])
                    else:
                        rag_pipe = get_rag_pipeline(cfg["rag_collection"])
                        rag_res = rag_pipe.query(question.strip(), top_k=cfg["rag_top_k"])
                except Exception as exc:  # noqa: BLE001
                    rag_err = str(exc)
        with right_status:
            with st.spinner(f"Running MeMo `{cfg['memo_strategy']}` (Ollama `{cfg['memo_model']}`)..."):
                try:
                    memo_pipe = get_memo_pipeline(cfg["ollama_host"], cfg["memo_model"])
                    memo_res = memo_pipe.query(
                        question.strip(),
                        max_stages=cfg["memo_stages"],
                        strategy=cfg["memo_strategy"],
                    )
                except Exception as exc:  # noqa: BLE001
                    memo_err = str(exc)

        st.session_state["last_arena"] = {
            "question": question.strip(),
            "rag": rag_res.to_dict() if rag_res else None,
            "memo": memo_res.to_dict() if memo_res else None,
            "rag_err": rag_err,
            "memo_err": memo_err,
        }

    state = st.session_state.get("last_arena")
    if not state:
        st.info("Click a preset above and press **Run Both Systems Live**, or open **Tab 2: Benchmark Dashboard** to explore all 50 saved Day 5 results instantly (zero API calls).")
        return

    st.divider()
    left, right = st.columns(2, gap="large")

    # ---- LEFT PANEL: RAG ----
    with left:
        st.markdown('<div class="rag-header"><h3>System A — Hybrid RAG</h3></div>', unsafe_allow_html=True)
        if state["rag_err"]:
            st.error(f"RAG error: {state['rag_err']}")
        elif state["rag"]:
            r = state["rag"]
            abst_badge = (
                '<span class="badge badge-slate">Abstained</span>'
                if r["abstained"]
                else '<span class="badge badge-green">Answered</span>'
            )
            fb_badge = (
                f'<span class="badge badge-red">Fallback → {r["model_used"]}</span>'
                if r["fell_back"]
                else f'<span class="badge badge-blue">{r["model_used"]}</span>'
            )
            st.markdown(
                f'{abst_badge} {fb_badge} '
                f'<span class="badge badge-slate">Index: {r["collection"]}</span> '
                f'<span class="badge badge-green">Verifiable File Provenance</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Answer:**\n\n{r['answer']}")

            if r["citations"]:
                cite_line = ", ".join(f"`{c['doc_id']}`" for c in r["citations"])
                st.markdown(f"**Citations:** {cite_line}")

            with st.expander(f"Retrieved Chunks ({len(r['retrieved_chunks'])})", expanded=True):
                for i, ch in enumerate(r["retrieved_chunks"], start=1):
                    st.markdown(
                        f"**{i}. `{ch['doc_id']}`** — *{ch['section']}* (`{ch['source_path']}`)\n\n"
                        f"`RRF={ch['rrf_score']:.4f}` · `Vector={ch['vector_score']:.3f} (#{ch['vector_rank']})` · "
                        f"`BM25={ch['bm25_score']:.2f} (#{ch['bm25_rank']})`"
                    )
                    st.caption(ch.get("raw_section_text", ch["text"])[:450])
                    if i < len(r["retrieved_chunks"]):
                        st.divider()

    # ---- RIGHT PANEL: MeMo ----
    with right:
        st.markdown('<div class="memo-header"><h3>System B — MeMo (Memory as a Model)</h3></div>', unsafe_allow_html=True)
        if state["memo_err"]:
            st.error(f"MeMo error (is Ollama running?): {state['memo_err']}")
        elif state["memo"]:
            m = state["memo"]
            abst_badge = (
                '<span class="badge badge-slate">Abstained</span>'
                if m["abstained"]
                else '<span class="badge badge-green">Answered</span>'
            )
            fb_badge = (
                f'<span class="badge badge-red">Fallback → {m["model_used"]}</span>'
                if m["fell_back"]
                else f'<span class="badge badge-orange">{m["model_used"]}</span>'
            )
            st.markdown(
                f'{abst_badge} {fb_badge} '
                f'<span class="badge badge-slate">Local: {m["memory_model_name"]}</span> '
                f'<span class="badge badge-orange">Parametric (Unverified)</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Answer:**\n\n{m['answer']}")

            if m["citations"]:
                ids_line = ", ".join(f"`{c['doc_id']}`" for c in m["citations"])
                st.markdown(f"**Mentioned IDs (unverified):** {ids_line}")

            with st.expander(f"Executive ↔ Memory Interview Transcript ({m['round_trips']} turn(s))", expanded=True):
                for i, t in enumerate(m["transcript"], start=1):
                    unk_tag = " · ⚠️ `UNKNOWN`" if t.get("memory_returned_unknown") else ""
                    st.markdown(
                        f'<div class="turn-box">'
                        f'<strong>Turn {i} — {t["stage_label"]}</strong>{unk_tag}<br/>'
                        f'<em>Plan:</em> {t.get("executive_reasoning", "")}<br/>'
                        f'<strong>Exec →</strong> {t["executive_question"]} '
                        f'<small>({t["exec_plan_latency_ms"]:.0f} ms)</small><br/>'
                        f'<strong>← Memo:</strong> {t["memory_answer"]} '
                        f'<small>({t["memory_latency_ms"]:.0f} ms)</small>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # ---- BOTTOM COMPARISON STRIP ----
    if state["rag"] and state["memo"]:
        r, m = state["rag"], state["memo"]
        st.divider()
        st.markdown("#### Side-by-Side Systems Metrics (Split Honestly)")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("RAG Lookup", f"{r['retrieval_latency_ms']:.0f} ms", help="ChromaDB + BM25 + RRF")
        c2.metric("MeMo Lookup", f"{m['memory_latency_ms']:.0f} ms", help="Local Ollama inference total")
        c3.metric("RAG Exec LLM", f"{r['llm_latency_ms']:.0f} ms", f"{r['round_trips']} round-trip")
        c4.metric("MeMo Exec LLM", f"{m['exec_latency_ms']:.0f} ms", f"{m['round_trips']} rt / {m['exec_llm_calls']} calls")
        c5.metric("RAG Total / Tokens", f"{r['total_latency_ms']/1000:.1f}s", f"{r['total_tokens']:,} tokens")
        c6.metric(
            "MeMo Total / Tokens",
            f"{m['total_latency_ms']/1000:.1f}s",
            f"{m['total_tokens']:,} tok ({m['exec_total_tokens']}+{m['memory_total_tokens']})",
        )


def _render_benchmark_dashboard() -> None:
    summary, detailed = load_eval_results()
    if not summary or not detailed:
        st.warning("No saved evaluation results found in `evaluation/results/`. Run `python -m evaluation.run_eval` first.")
        return

    meta = summary["benchmark_meta"]
    rag = summary["rag"]
    memo = summary["memo"]

    r1, m1 = rag["dimension_1_accuracy_reasoning"], memo["dimension_1_accuracy_reasoning"]
    r2, m2 = rag["dimension_2_trust_grounding"], memo["dimension_2_trust_grounding"]
    r3, m3 = rag["dimension_3_maintenance_freshness"], memo["dimension_3_maintenance_freshness"]
    r4, m4 = rag["dimension_4_systems_engineering"], memo["dimension_4_systems_engineering"]

    # Header + Fairness Audit Strip
    st.markdown("### 50-Question Empirical Benchmark Dashboard")
    rag_fa, memo_fa = rag["fairness_audit"], memo["fairness_audit"]
    st.info(
        f"**Fairness Audit:** Both systems + Judge used **`{', '.join(rag_fa['models_seen'])}`** "
        f"| RAG fallbacks: **{rag_fa['fallback_questions']}/{rag_fa['total_questions']}** "
        f"| MeMo fallbacks: **{memo_fa['fallback_questions']}/{memo_fa['total_questions']}** "
        f"| RAG `top_k={meta['rag_top_k']}`, MeMo `max_stages={meta['memo_max_stages']}`"
    )

    # Top KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Overall Acc (50 Qs)", f"RAG {r1['overall_accuracy_all_pct']:.1f}%", f"vs MeMo {m1['overall_accuracy_all_pct']:.1f}%")
    k2.metric("Single-Hop (15 Qs)", f"RAG {r1['single_hop_accuracy_pct']:.1f}%", f"vs MeMo {m1['single_hop_accuracy_pct']:.1f}%")
    k3.metric("Abstention (10 Qs)", f"RAG {r2['unanswerable_judge_abstention_pct']:.1f}%", f"vs MeMo {m2['unanswerable_judge_abstention_pct']:.1f}%")
    k4.metric("Freshness Pass (10 Qs)", f"RAG {r3['freshness_strict_pass_pct']:.1f}%", f"vs MeMo {m3['freshness_strict_pass_pct']:.1f}%")
    k5.metric("Mean Total Latency", f"RAG {r4['wall_clock_latency_ms']['total_mean_ms']/1000:.1f}s", f"vs MeMo {m4['wall_clock_latency_ms']['total_mean_ms']/1000:.1f}s")

    st.divider()

    # Row 1: Dimensions 1 & 2
    d1_col, d2_col = st.columns(2)
    with d1_col:
        st.plotly_chart(
            _bar_chart(
                "Dimension 1 — Accuracy & Reasoning (%)",
                ["Overall (50)", "Core Ans (30)", "Single-Hop", "Multi-Hop", "Token F1", "Exact Match"],
                [
                    r1["overall_accuracy_all_pct"], r1["core_answerable_accuracy_pct"],
                    r1["single_hop_accuracy_pct"], r1["multi_hop_accuracy_pct"],
                    r1["core_mean_token_f1_pct"], r1["core_exact_match_pct"],
                ],
                [
                    m1["overall_accuracy_all_pct"], m1["core_answerable_accuracy_pct"],
                    m1["single_hop_accuracy_pct"], m1["multi_hop_accuracy_pct"],
                    m1["core_mean_token_f1_pct"], m1["core_exact_match_pct"],
                ],
                y_range=[0, 115],
            ),
            width="stretch",
        )
    with d2_col:
        st.plotly_chart(
            _bar_chart(
                "Dimension 2 — Trust & Grounding (%)",
                ["Abstention", "Hallucination*", "Faithfulness", "Citations", "File Provenance"],
                [
                    r2["unanswerable_judge_abstention_pct"], r2["unanswerable_hallucination_pct"],
                    r2["faithfulness_pct"], r2["citation_present_rate_pct"],
                    r2["verifiable_file_provenance_pct"],
                ],
                [
                    m2["unanswerable_judge_abstention_pct"], m2["unanswerable_hallucination_pct"],
                    m2["faithfulness_pct"], m2["citation_present_rate_pct"],
                    m2["verifiable_file_provenance_pct"],
                ],
                y_range=[0, 115],
            ),
            width="stretch",
        )
        st.caption("*Lower is better for Hallucination Rate. Faithfulness measures fidelity to each system's **own** evidence (chunks vs. transcript).")

    # Row 2: Dimensions 3 & 4
    d3_col, d4_col = st.columns(2)
    with d3_col:
        st.plotly_chart(
            _bar_chart(
                "Dimension 3 — Maintenance & Freshness (%)",
                ["Freshness Mean", "Strict Pass", "Stale Old-Answer*"],
                [
                    r3["freshness_mean_score_pct"],
                    r3["freshness_strict_pass_pct"],
                    r3["stale_old_answer_rate_pct"],
                ],
                [
                    m3["freshness_mean_score_pct"],
                    m3["freshness_strict_pass_pct"],
                    m3["stale_old_answer_rate_pct"],
                ],
                y_range=[0, 115],
            ),
            width="stretch",
        )
        st.caption("*No LLM retraining: RAG uses the ~21s re-ingested `updated` index; MeMo stays on its trained baseline weights.")

    with d4_col:
        rl = r4["wall_clock_latency_ms"]
        ml = m4["wall_clock_latency_ms"]
        fig_lat = go.Figure(
            data=[
                go.Bar(
                    name="Knowledge Lookup (Chroma+BM25 / Ollama)",
                    x=["Hybrid RAG", "MeMo (1.5B)"],
                    y=[rl["lookup_mean_ms"] / 1000.0, ml["lookup_mean_ms"] / 1000.0],
                    marker_color="#0EA5E9",
                    text=[f"{rl['lookup_mean_ms']:.0f}ms", f"{ml['lookup_mean_ms']/1000:.1f}s"],
                    textposition="auto",
                ),
                go.Bar(
                    name="Executive LLM API",
                    x=["Hybrid RAG", "MeMo (1.5B)"],
                    y=[rl["exec_mean_ms"] / 1000.0, ml["exec_mean_ms"] / 1000.0],
                    marker_color="#6366F1",
                    text=[f"{rl['exec_mean_ms']/1000:.1f}s", f"{ml['exec_mean_ms']/1000:.1f}s"],
                    textposition="auto",
                ),
            ]
        )
        fig_lat.update_layout(
            title="Dimension 4a — Split Mean Wall-Clock Latency (s)",
            barmode="stack",
            yaxis_title="Seconds (lower is faster)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=30, r=20, t=60, b=40),
            height=340,
        )
        st.plotly_chart(fig_lat, width="stretch")
        st.caption(meta["note_latency"])

    # Architectural Cost + Upfront Build Cost Table
    st.markdown("#### Dimension 4b — Architectural Overhead & Upfront Build Cost")
    ra, ma = r4["architectural"], m4["architectural"]
    rb, mb = r4["upfront_build_cost"], m4["upfront_build_cost"]
    cost_df = pd.DataFrame(
        [
            {"Metric": "Mean Round-Trips (Exec ↔ Knowledge)", "Hybrid RAG": f"{ra['mean_round_trips']:.2f}", "MeMo (1.5B)": f"{ma['mean_round_trips']:.2f}"},
            {"Metric": "Mean Executive LLM Calls", "Hybrid RAG": f"{ra['mean_exec_llm_calls']:.2f}", "MeMo (1.5B)": f"{ma['mean_exec_llm_calls']:.2f}"},
            {"Metric": "Mean Total Tokens (Exec + Memory)", "Hybrid RAG": f"{ra['mean_total_tokens']:.1f} ({ra['mean_exec_tokens']:.0f}+0)", "MeMo (1.5B)": f"{ma['mean_total_tokens']:.1f} ({ma['mean_exec_tokens']:.0f}+{ma['mean_memory_tokens']:.0f})"},
            {"Metric": "Upfront Synthetic LLM Tokens", "Hybrid RAG": f"{rb.get('synthetic_llm_tokens', 0):,}", "MeMo (1.5B)": f"{mb.get('synthetic_llm_tokens', 0):,} ({mb.get('synthetic_qa_pairs', 0)} Q&As)"},
            {"Metric": "GPU Fine-Tuning Required", "Hybrid RAG": "No", "MeMo (1.5B)": "Yes (Colab T4 QLoRA, ~5–10 min)"},
            {"Metric": "Disk Footprint", "Hybrid RAG": str(rb.get("storage_footprint_mb", "~15 MB")), "MeMo (1.5B)": f"{mb.get('exported_gguf_mb', 986):.0f} MB GGUF"},
            {"Metric": "Knowledge Update Cost", "Hybrid RAG": "~21s re-ingest (0 retrain)", "MeMo (1.5B)": "Regenerate + retrain + re-export (~20–25 min)"},
        ]
    )
    st.dataframe(cost_df, width="stretch", hide_index=True)

    st.divider()

    # Question-by-Question Explorer
    st.markdown("### Question-by-Question Explorer (All 50 Benchmark Questions)")
    rows = build_comparison_rows(detailed)
    f1, f2 = st.columns(2)
    q_type_sel = f1.selectbox("Filter by Question Type", ["All", "single_hop", "multi_hop", "unanswerable", "updated_fact"])
    outcome_sel = f2.selectbox("Filter by Outcome", ["All", "RAG > MeMo", "MeMo > RAG", "Tie (Both Right)", "Tie (Both Wrong)", "Tie (Partial)"])

    filtered = filter_comparison_rows(rows, q_type=q_type_sel, outcome=outcome_sel)
    st.caption(f"Showing **{len(filtered)}** of {len(rows)} questions.")
    if not filtered:
        return

    table_df = pd.DataFrame(
        [
            {
                "ID": r["q_id"],
                "Type": r["q_type"],
                "Outcome": r["outcome"],
                "RAG Acc": r["rag_acc"],
                "MeMo Acc": r["memo_acc"],
                "RAG ms": r["rag_ms"],
                "MeMo ms": r["memo_ms"],
                "MeMo RT": r["memo_rt"],
                "Question": r["question"],
            }
            for r in filtered
        ]
    )
    st.dataframe(table_df, width="stretch", hide_index=True, height=280)

    selected_id = st.selectbox(
        "Inspect Detailed Trace for Question ID",
        options=[r["q_id"] for r in filtered],
        index=0,
    )
    sel = next(r for r in filtered if r["q_id"] == selected_id)
    rr, mr = sel["rag_record"], sel["memo_record"]

    st.markdown(f"**Question ({sel['q_id']} · `{sel['q_type']}`):** {sel['question']}")
    st.markdown(f"**Reference Expected:** {sel['expected_answer']}")

    el, er = st.columns(2)
    with el:
        st.markdown(f"#### RAG — Score `{rr['accuracy_score']}` · Faith `{rr['faithfulness_score']}` (`{rr['collection_used']}`)")
        st.write(rr["answer"])
        st.caption(f"**Judge Rationale:** {rr.get('accuracy_rationale', '')}")
        st.caption(f"**Retrieved Doc IDs:** {', '.join(rr.get('retrieved_doc_ids', []))}")
    with er:
        st.markdown(f"#### MeMo — Score `{mr['accuracy_score']}` · Faith `{mr['faithfulness_score']}` (`rt={mr['round_trips']}`)")
        st.write(mr["answer"])
        st.caption(f"**Judge Rationale:** {mr.get('accuracy_rationale', '')}")
        with st.expander("View MeMo Interview Transcript", expanded=True):
            for i, t in enumerate(mr.get("transcript", []), start=1):
                st.markdown(f"**{i}. {t['stage_label']}**  \n`Exec →` {t['executive_question']}  \n`← Memo:` {t['memory_answer']}")


def main() -> None:
    cfg = _render_sidebar()
    st.title("⚖️ MeMo vs. RAG — Empirical AI Systems Arena")
    st.caption(
        "Side-by-side comparison of Hybrid Retrieval-Augmented Generation (ChromaDB + BM25) "
        "vs. Memory as a Model (QLoRA fine-tuned Qwen2.5-1.5B via Ollama) using the exact same Executive LLM."
    )

    tab1, tab2 = st.tabs(["⚔️ Live Arena", "📊 Benchmark Dashboard (50 Qs)"])
    with tab1:
        _render_live_arena(cfg)
    with tab2:
        _render_benchmark_dashboard()


if __name__ == "__main__":
    main()
