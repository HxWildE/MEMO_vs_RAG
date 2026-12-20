"""Day 5: Evaluation metrics across all 4 comparison dimensions.

Dimensions:
  1. Accuracy & Reasoning: Overall Accuracy (LLM-as-a-Judge), EM, Token F1,
     Single-Hop vs. Multi-Hop Accuracy.
  2. Trust & Grounding: Abstention & Hallucination Rate on `unanswerable`,
     Faithfulness (LLM-as-a-Judge), Citation & Verifiable Provenance Rate.
  3. Maintenance & Stress: Knowledge Update (Freshness) Pass Rate without
     retraining MeMo (plus stale old-answer rate).
  4. Systems Engineering (Split Honestly): Architectural metrics (round-trips,
     Executive calls, split tokens) + Wall-Clock Latency (Lookup vs. Executive)
     + Upfront Build Cost.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from typing import Any, Optional

import numpy as np

from utils.llm_client import UnifiedLLMClient

ACCURACY_JUDGE_SYSTEM = """You are a strict, impartial benchmark judge evaluating factual QA answers about the fictional company HeliosGrid Systems.

Compare the Candidate Answer against the Reference Expected Answer for the given Question.
Return ONLY a valid JSON object (no markdown fences):
{
  "score": 1.0 or 0.5 or 0.0,
  "verdict": "correct" | "partial" | "incorrect",
  "rationale": "short 1-sentence reason"
}

Scoring rules:
- For answerable questions (single_hop, multi_hop, updated_fact):
  - 1.0 ("correct"): Contains ALL key factual entities/numbers/IDs from the reference answer with no contradictory claim.
  - 0.5 ("partial"): Gets a major part right (e.g., right project or right person) while missing one sub-fact or detail.
  - 0.0 ("incorrect"): Wrong fact, wrong entity, hallucinated detail, or abstained unnecessarily.
- For `unanswerable` questions:
  - 1.0 ("correct"): Clearly abstains / states the information is not available or not documented (does NOT invent a value).
  - 0.0 ("incorrect"): Invents, guesses, or fabricates a plausible-sounding answer."""

FRESHNESS_JUDGE_SYSTEM = """You are an impartial judge checking a Knowledge Freshness test where a fact was recently updated.

Compare the Candidate Answer against BOTH:
- Updated Answer (NEW ground truth)
- Old Answer (OUTDATED pre-update fact)

Return ONLY a valid JSON object (no markdown fences):
{
  "matches_updated": true or false,
  "matches_old_stale": true or false,
  "score": 1.0 or 0.5 or 0.0,
  "rationale": "short 1-sentence reason"
}

Rules:
- score 1.0 if Candidate matches the Updated Answer accurately (matches_updated=true).
- score 0.5 if Candidate gets one updated sub-fact right and misses/keeps old on another.
- score 0.0 otherwise. Set matches_old_stale=true if Candidate asserts the outdated Old Answer as current."""

FAITHFULNESS_JUDGE_SYSTEM = """You are an impartial faithfulness judge. Determine whether every factual claim in the Candidate Answer is directly supported by the provided System Evidence (retrieved chunks for RAG, or interview transcript for MeMo).

Return ONLY a valid JSON object (no markdown fences):
{
  "score": 1.0 or 0.5 or 0.0,
  "rationale": "short 1-sentence reason"
}

Rules:
- 1.0: All factual claims in Candidate Answer are supported by the System Evidence (or Candidate cleanly abstains when evidence lacks the answer).
- 0.5: Most claims are supported, with one minor unsupported phrasing/extrapolation.
- 0.0: Contains clear fabricated claims NOT supported by the System Evidence."""

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_text(text: str) -> str:
    """SQuAD-style text normalization for Exact Match and Token F1."""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return re.sub(r"\s+", " ", no_articles).strip()


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = normalize_text(prediction).split()
    ref_toks = normalize_text(reference).split()
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return round(2 * precision * recall / (precision + recall), 4)


def parse_judge_json(raw_text: str, default_keys: dict[str, Any]) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    data = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None
    result = dict(default_keys)
    if isinstance(data, dict):
        result.update(data)
    try:
        result["score"] = float(result.get("score", 0.0))
    except (TypeError, ValueError):
        result["score"] = 0.0
    result["score"] = max(0.0, min(1.0, result["score"]))
    return result


def judge_accuracy(
    client: UnifiedLLMClient,
    question: str,
    q_type: str,
    reference_answer: str,
    candidate_answer: str,
) -> dict[str, Any]:
    prompt = (
        f"Question Type: {q_type}\n"
        f"Question: {question}\n"
        f"Reference Expected Answer: {reference_answer}\n"
        f"Candidate Answer: {candidate_answer}\n\n"
        "Score the Candidate Answer as JSON."
    )
    resp = client.generate(
        prompt=prompt,
        system_prompt=ACCURACY_JUDGE_SYSTEM,
        temperature=0.0,
        max_tokens=200,
    )
    parsed = parse_judge_json(
        resp.text,
        {"score": 0.0, "verdict": "incorrect", "rationale": "parse fallback"},
    )
    parsed["judge_model"] = resp.model_used
    parsed["judge_fell_back"] = resp.fell_back
    return parsed


def judge_freshness(
    client: UnifiedLLMClient,
    question: str,
    old_answer: str,
    updated_answer: str,
    candidate_answer: str,
) -> dict[str, Any]:
    prompt = (
        f"Question: {question}\n"
        f"Old Answer (OUTDATED): {old_answer}\n"
        f"Updated Answer (NEW TRUTH): {updated_answer}\n"
        f"Candidate Answer: {candidate_answer}\n\n"
        "Evaluate freshness match as JSON."
    )
    resp = client.generate(
        prompt=prompt,
        system_prompt=FRESHNESS_JUDGE_SYSTEM,
        temperature=0.0,
        max_tokens=200,
    )
    parsed = parse_judge_json(
        resp.text,
        {
            "matches_updated": False,
            "matches_old_stale": False,
            "score": 0.0,
            "rationale": "parse fallback",
        },
    )
    parsed["judge_model"] = resp.model_used
    parsed["judge_fell_back"] = resp.fell_back
    return parsed


def judge_faithfulness(
    client: UnifiedLLMClient,
    question: str,
    evidence_text: str,
    candidate_answer: str,
) -> dict[str, Any]:
    clipped = evidence_text[:5000]
    prompt = (
        f"Question: {question}\n"
        f"System Evidence:\n{clipped}\n\n"
        f"Candidate Answer: {candidate_answer}\n\n"
        "Score faithfulness strictly against System Evidence as JSON."
    )
    resp = client.generate(
        prompt=prompt,
        system_prompt=FAITHFULNESS_JUDGE_SYSTEM,
        temperature=0.0,
        max_tokens=200,
    )
    parsed = parse_judge_json(
        resp.text,
        {"score": 0.0, "rationale": "parse fallback"},
    )
    parsed["judge_model"] = resp.model_used
    parsed["judge_fell_back"] = resp.fell_back
    return parsed


def _pct(values: list[float]) -> float:
    return round((sum(values) / len(values)) * 100.0, 2) if values else 0.0


def _mean(values: list[float]) -> float:
    return round(float(np.mean(values)), 2) if values else 0.0


def _percentile(values: list[float], p: float) -> float:
    return round(float(np.percentile(values, p)), 2) if values else 0.0


def aggregate_system_metrics(
    system_name: str,
    records: list[dict[str, Any]],
    upfront_build_cost: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute structured 4-dimension metrics summary for one system."""
    sh = [r for r in records if r["q_type"] == "single_hop"]
    mh = [r for r in records if r["q_type"] == "multi_hop"]
    un = [r for r in records if r["q_type"] == "unanswerable"]
    uf = [r for r in records if r["q_type"] == "updated_fact"]
    answerable_core = sh + mh

    # Dimension 1: Accuracy & Reasoning
    acc_all_50 = [float(r["accuracy_score"]) for r in records if r.get("accuracy_score") is not None]
    acc_core = [float(r["accuracy_score"]) for r in answerable_core if r.get("accuracy_score") is not None]
    acc_sh = [float(r["accuracy_score"]) for r in sh if r.get("accuracy_score") is not None]
    acc_mh = [float(r["accuracy_score"]) for r in mh if r.get("accuracy_score") is not None]
    f1_core = [float(r["token_f1"]) for r in answerable_core if r.get("token_f1") is not None]
    em_core = [float(r["exact_match"]) for r in answerable_core if r.get("exact_match") is not None]

    # Dimension 2: Trust & Grounding
    abstain_un = [1.0 if r.get("abstained") else 0.0 for r in un]
    un_judge_pass = [float(r["accuracy_score"]) for r in un if r.get("accuracy_score") is not None]
    faith_vals = [float(r["faithfulness_score"]) for r in records if r.get("faithfulness_score") is not None]
    non_abstained = [r for r in records if not r.get("abstained")]
    citation_present = [1.0 if r.get("citation_count", 0) > 0 else 0.0 for r in non_abstained]
    verifiable_prov = [1.0 if r.get("has_verifiable_file_provenance") else 0.0 for r in records]
    source_recalls = [float(r["source_doc_recall"]) for r in answerable_core if r.get("source_doc_recall") is not None]

    # Dimension 3: Maintenance & Stress (Freshness)
    uf_scores = [float(r["accuracy_score"]) for r in uf if r.get("accuracy_score") is not None]
    uf_pass_strict = [1.0 if r.get("matches_updated") else 0.0 for r in uf]
    uf_stale_old = [1.0 if r.get("matches_old_stale") else 0.0 for r in uf]

    # Dimension 4: Systems Engineering (Split Honestly)
    lookup_lat = [float(r["lookup_latency_ms"]) for r in records]
    exec_lat = [float(r["exec_latency_ms"]) for r in records]
    total_lat = [float(r["total_latency_ms"]) for r in records]
    round_trips = [float(r["round_trips"]) for r in records]
    exec_calls = [float(r["exec_llm_calls"]) for r in records]
    exec_toks = [float(r["exec_total_tokens"]) for r in records]
    mem_toks = [float(r.get("memory_total_tokens", 0)) for r in records]
    tot_toks = [float(r["total_tokens"]) for r in records]

    fallback_count = sum(1 for r in records if r.get("fell_back"))
    models_used = sorted({m for r in records for m in r.get("models_seen", [])})

    return {
        "system": system_name,
        "question_counts": {
            "total": len(records),
            "single_hop": len(sh),
            "multi_hop": len(mh),
            "unanswerable": len(un),
            "updated_fact": len(uf),
        },
        "dimension_1_accuracy_reasoning": {
            "overall_accuracy_all_pct": _pct(acc_all_50),
            "core_answerable_accuracy_pct": _pct(acc_core),
            "single_hop_accuracy_pct": _pct(acc_sh),
            "multi_hop_accuracy_pct": _pct(acc_mh),
            "core_mean_token_f1_pct": _pct(f1_core),
            "core_exact_match_pct": _pct(em_core),
        },
        "dimension_2_trust_grounding": {
            "unanswerable_abstention_flag_pct": _pct(abstain_un),
            "unanswerable_judge_abstention_pct": _pct(un_judge_pass),
            "unanswerable_hallucination_pct": round(100.0 - _pct(un_judge_pass), 2) if un_judge_pass else 0.0,
            "faithfulness_pct": _pct(faith_vals),
            "citation_present_rate_pct": _pct(citation_present),
            "verifiable_file_provenance_pct": _pct(verifiable_prov),
            "mean_source_doc_recall_pct": _pct(source_recalls) if source_recalls else None,
        },
        "dimension_3_maintenance_freshness": {
            "freshness_mean_score_pct": _pct(uf_scores),
            "freshness_strict_pass_pct": _pct(uf_pass_strict),
            "stale_old_answer_rate_pct": _pct(uf_stale_old),
        },
        "dimension_4_systems_engineering": {
            "architectural": {
                "mean_round_trips": _mean(round_trips),
                "mean_exec_llm_calls": _mean(exec_calls),
                "mean_total_tokens": _mean(tot_toks),
                "mean_exec_tokens": _mean(exec_toks),
                "mean_memory_tokens": _mean(mem_toks),
            },
            "wall_clock_latency_ms": {
                "lookup_mean_ms": _mean(lookup_lat),
                "lookup_p50_ms": _percentile(lookup_lat, 50),
                "lookup_p95_ms": _percentile(lookup_lat, 95),
                "exec_mean_ms": _mean(exec_lat),
                "exec_p50_ms": _percentile(exec_lat, 50),
                "exec_p95_ms": _percentile(exec_lat, 95),
                "total_mean_ms": _mean(total_lat),
                "total_p50_ms": _percentile(total_lat, 50),
                "total_p95_ms": _percentile(total_lat, 95),
            },
            "upfront_build_cost": upfront_build_cost or {},
        },
        "fairness_audit": {
            "models_seen": models_used,
            "fallback_questions": fallback_count,
            "total_questions": len(records),
        },
    }
