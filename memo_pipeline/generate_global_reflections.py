#!/usr/bin/env python3
"""Generate clean, ZERO-LEAKAGE global catalog/directory reflections for MeMo-v3.

Why this exists:
  Probing `memo-model-3b` on "List ALL teams/projects/incidents/policies" returned
  `UNKNOWN:` (teams/projects) or hallucinated IDs like `INC-2026-099` and `POL-PRJ-05`
  because `reflections_qa.jsonl` only contained 1-doc and 2-doc pair Q&As.

Design rules (strictly fair, zero test leakage!):
  - Reads ONLY `data/raw_docs/` (NEVER reads `global_agg_benchmark.json` or `eval_benchmark.json`).
  - Teaches **canonical inventory/directory listings** (exact lists of teams, projects,
    architecture systems, incidents, policies + grouped listings by owner team, status,
    severity, and year) so `memo-model-3b-global` acts as a faithful memorized catalog.
  - Does NOT pre-compute benchmark test rollups (no hardcoded sums like "75", "$7.01M",
    "500 minutes", or "62.5 min avg") — the Executive LLM computes arithmetic at query time!
  - Merges cleanly with `data/reflections_qa.jsonl` (1,312 rows) into
    `data/reflections_v3_global.jsonl`.

Pure Python stdlib, deterministic, 0 API cost.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from memo_pipeline.constants import MEMORY_MODEL_SYSTEM_PROMPT
from rag_pipeline.text_utils import parse_frontmatter

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DOCS_DIR = ROOT_DIR / "data" / "raw_docs"
BASE_REFLECTIONS = ROOT_DIR / "data" / "reflections_qa.jsonl"
ADDON_OUT = ROOT_DIR / "data" / "reflections_global_addon.jsonl"
MERGED_OUT = ROOT_DIR / "data" / "reflections_v3_global.jsonl"


def _parse_field(pattern: str, text: str, default: str = "") -> str:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default


def _extract_catalog(raw_dir: Path = RAW_DOCS_DIR) -> dict[str, list[dict[str, Any]]]:
    catalog: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for md_path in sorted(raw_dir.rglob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)
        cat = meta.get("category", "")
        rec: dict[str, Any] = {
            "id": meta.get("id", ""),
            "title": meta.get("title", ""),
            "owner_team": meta.get("owner_team", ""),
            "status": meta.get("status", ""),
            "last_updated": meta.get("last_updated", ""),
            "path": md_path.relative_to(raw_dir).as_posix(),
        }
        if cat == "teams":
            rec["lead"] = _parse_field(r"\*\*Team Lead:\*\*\s*([^\n(]+)", body)
            rec["office"] = _parse_field(r"\*\*Primary Office:\*\*\s*([^\n]+)", body)
            rec["headcount"] = _parse_field(r"\*\*Headcount:\*\*\s*(\d+)", body)
            rec["pd_key"] = _parse_field(r"\*\*PagerDuty Escalation Key:\*\*\s*`([^`]+)`", body)
            rec["slack"] = _parse_field(r"\*\*Slack Channel:\*\*\s*`([^`]+)`", body)
        elif cat == "projects":
            rec["codename"] = _parse_field(r"\*\*Internal Codename:\*\*\s*`([^`]+)`", body)
            rec["budget"] = _parse_field(r"\*\*Annual Budget:\*\*\s*`([^`]+)`", body)
            rec["ga_date"] = _parse_field(r"since `(\d{4}-\d{2}-\d{2})`", body, "Beta (no GA yet)")
        elif cat == "incidents":
            rec["date"] = _parse_field(r"\*\*Date:\*\*\s*`([^`]+)`", body)
            rec["severity"] = _parse_field(r"\*\*Severity:\*\*\s*`([^`]+)`", body)
            rec["duration_min"] = _parse_field(r"\*\*Duration:\*\*\s*`(\d+)\s*minutes`", body)
        catalog[cat].append(rec)
    return catalog


def _qa_pair(question: str, answer: str, kind: str = "global_catalog") -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": MEMORY_MODEL_SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "kind": kind,
            "sources": ["data/raw_docs/ (catalog)"],
            "task_key": f"catalog::{kind}",
            "model_used": "deterministic_stdlib",
        },
    }


def _repeat_variants(questions: list[str], answer: str, kind: str) -> list[dict[str, Any]]:
    return [_qa_pair(q, answer, kind=kind) for q in questions]


def build_global_catalog_rows(raw_dir: Path = RAW_DOCS_DIR) -> list[dict[str, Any]]:
    cat = _extract_catalog(raw_dir)
    teams = sorted(cat["teams"], key=lambda x: x["id"])
    projects = sorted(cat["projects"], key=lambda x: x["id"])
    arch = sorted(cat["architecture"], key=lambda x: x["id"])
    incidents = sorted(cat["incidents"], key=lambda x: x["id"])
    policies = sorted(cat["policies"], key=lambda x: x["id"])

    rows: list[dict[str, Any]] = []

    # 1. Teams directory (multiple phrasings — repeated for crisp recall!)
    team_lines = "\n".join(
        f"- {t['id']}: lead={t['lead']}, office={t['office']}, headcount={t['headcount']} engineers, PD={t['pd_key']}, Slack={t['slack']}"
        for t in teams
    )
    rows.extend(
        _repeat_variants(
            [
                "List ALL teams at HeliosGrid Systems with their office, lead, and headcount.",
                "Give me the complete directory of all HeliosGrid Systems teams.",
                "What is the full list of teams at HeliosGrid Systems?",
                "Enumerate every team in the HeliosGrid wiki including primary office and engineer headcount.",
                "Which teams exist at HeliosGrid Systems? Include each team's office and headcount.",
            ],
            f"HeliosGrid Systems has these teams:\n{team_lines}",
            "catalog_teams",
        )
    )

    # 2. Projects directory
    proj_lines = "\n".join(
        f"- {p['id']} ({p['codename']}): owner={p['owner_team']}, status={p['status']}, budget={p['budget']}, GA={p['ga_date']}"
        for p in projects
    )
    rows.extend(
        _repeat_variants(
            [
                "List ALL projects at HeliosGrid Systems with their owner team, status, and annual budget.",
                "Give me the complete catalog of all HeliosGrid Systems projects.",
                "What is the full list of projects in the HeliosGrid wiki?",
                "Enumerate every HeliosGrid project with codename, owner, status, budget, and GA date.",
                "Which projects exist at HeliosGrid Systems? Include budget, status, and owner team.",
            ],
            f"HeliosGrid Systems has these projects:\n{proj_lines}",
            "catalog_projects",
        )
    )

    # 3. Incidents directory
    inc_lines = "\n".join(
        f"- {i['id']}: date={i['date']}, severity={i['severity']}, duration={i['duration_min']} minutes, owner={i['owner_team']}"
        for i in incidents
    )
    rows.extend(
        _repeat_variants(
            [
                "List ALL incidents at HeliosGrid Systems with their date, severity, duration, and owner team.",
                "Give me the complete directory of all documented HeliosGrid incidents.",
                "What is the full list of incidents in the HeliosGrid wiki?",
                "Enumerate every incident ID at HeliosGrid Systems with date, severity, duration in minutes, and primary responder team.",
                "Which incidents are documented in the HeliosGrid wiki? Include date, severity, duration, and owner.",
            ],
            f"HeliosGrid Systems has these documented incidents:\n{inc_lines}",
            "catalog_incidents",
        )
    )

    # 4. Policies directory
    pol_lines = "\n".join(
        f"- {p['id']}: title={p['title']}, owner={p['owner_team']}"
        for p in policies
    )
    rows.extend(
        _repeat_variants(
            [
                "List ALL internal policies at HeliosGrid Systems with their owner team.",
                "Give me the complete directory of all HeliosGrid Systems policy documents.",
                "What is the full list of policies in the HeliosGrid wiki?",
                "Enumerate every policy ID at HeliosGrid Systems and its owning team.",
                "Which internal policy documents exist at HeliosGrid Systems?",
            ],
            f"HeliosGrid Systems has these internal policies:\n{pol_lines}",
            "catalog_policies",
        )
    )

    # 5. Architecture directory
    arch_lines = "\n".join(
        f"- {a['id']}: title={a['title']}, owner={a['owner_team']}"
        for a in arch
    )
    rows.extend(
        _repeat_variants(
            [
                "List ALL architecture components at HeliosGrid Systems with their owner team.",
                "Give me the complete directory of all HeliosGrid Systems architecture docs.",
                "What is the full list of architecture systems in the HeliosGrid wiki?",
            ],
            f"HeliosGrid Systems has these architecture documents:\n{arch_lines}",
            "catalog_architecture",
        )
    )

    # 6. Exact per-team ownership rosters (so model knows empty sets too — no fake ownership!)
    for t in teams:
        tid = t["id"]
        t_projs = [f"{p['id']} ({p['budget']}, {p['status']})" for p in projects if p["owner_team"] == tid]
        t_incs = [f"{i['id']} ({i['date']}, {i['severity']}, {i['duration_min']} min)" for i in incidents if i["owner_team"] == tid]
        t_pols = [f"{p['id']}" for p in policies if p["owner_team"] == tid]
        t_arch = [f"{a['id']}" for a in arch if a["owner_team"] == tid]

        proj_str = ", ".join(t_projs) if t_projs else "NONE (owns no projects)"
        inc_str = ", ".join(t_incs) if t_incs else "NONE (owns no documented incidents)"
        pol_str = ", ".join(t_pols) if t_pols else "NONE (owns no internal policies)"
        arch_str = ", ".join(t_arch) if t_arch else "NONE"

        roster_ans = (
            f"Ownership roster for {tid} (office={t['office']}, headcount={t['headcount']} engineers, lead={t['lead']}):\n"
            f"- Projects: {proj_str}\n"
            f"- Incidents: {inc_str}\n"
            f"- Policies: {pol_str}\n"
            f"- Architecture: {arch_str}"
        )
        rows.extend(
            _repeat_variants(
                [
                    f"List everything owned by {tid} (projects, incidents, policies, and architecture).",
                    f"What is the complete ownership roster for {tid} at HeliosGrid Systems?",
                    f"Which projects, incidents, and policies belong to {tid}?",
                ],
                roster_ans,
                "catalog_team_roster",
            )
        )

    # 7. Exact grouped listings by status, severity, and year (catalog slices, NOT pre-computed answers!)
    for status in ("GA", "Beta"):
        items = [f"{p['id']} ({p['owner_team']}, {p['budget']}, GA={p['ga_date']})" for p in projects if p["status"] == status]
        rows.extend(
            _repeat_variants(
                [
                    f"List all HeliosGrid projects with status {status}.",
                    f"Which projects at HeliosGrid Systems are currently in {status} status?",
                ],
                f"Projects with status {status}: " + "; ".join(items) + ".",
                "catalog_by_status",
            )
        )

    for sev in ("SEV1", "SEV2", "SEV3"):
        items = [f"{i['id']} ({i['date']}, {i['duration_min']} min, owner={i['owner_team']})" for i in incidents if i["severity"] == sev]
        rows.extend(
            _repeat_variants(
                [
                    f"List all {sev} incidents at HeliosGrid Systems.",
                    f"Which documented incidents have severity {sev}?",
                ],
                f"{sev} incidents at HeliosGrid Systems: " + "; ".join(items) + ".",
                "catalog_by_severity",
            )
        )

    for yr in ("2025", "2026"):
        items = [f"{i['id']} ({i['date']}, {i['severity']}, {i['duration_min']} min, owner={i['owner_team']})" for i in incidents if i["date"].startswith(yr)]
        rows.extend(
            _repeat_variants(
                [
                    f"List all HeliosGrid incidents that occurred in {yr}.",
                    f"Which documented incidents happened in {yr}?",
                ],
                f"Incidents in {yr}: " + "; ".join(items) + ".",
                "catalog_by_year",
            )
        )

    return rows


def main() -> None:
    addon_rows = build_global_catalog_rows()
    ADDON_OUT.parent.mkdir(parents=True, exist_ok=True)
    with ADDON_OUT.open("w", encoding="utf-8") as fh:
        for row in addon_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    merged: list[str] = []
    if BASE_REFLECTIONS.exists():
        merged.extend(
            line.strip()
            for line in BASE_REFLECTIONS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    merged.extend(json.dumps(row, ensure_ascii=False) for row in addon_rows)
    MERGED_OUT.write_text("\n".join(merged) + "\n", encoding="utf-8")

    print(f"Generated {len(addon_rows)} global catalog Q&As -> {ADDON_OUT.relative_to(ROOT_DIR)}")
    print(f"Merged dataset ({len(merged)} total rows) -> {MERGED_OUT.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
