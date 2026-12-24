#!/usr/bin/env python3
"""Generate 220 adversarial look-alike distractor Markdown docs in `data/noise_docs/`.

Purpose (reproducing the MeMo paper's BrowseComp-Plus distractor stress test!):
  - Keeps `data/raw_docs/` (38 real docs) 100% untouched.
  - Adds 220 noisy, archived, draft, staging, and sibling-ID decoy documents
    sharing the exact same HeliosGrid keywords (Project Vega, Team Solstice,
    INC-2025-041, HSM-Alpha, POL-INC-01, VaultToken-v4, PulseMesh, etc.)!
  - Ingested into a separate `noisy` ChromaDB + BM25 index (258 total docs) so
    we can empirically measure how Single-Pass RAG and Iterative RAG degrade
    under heavy retrieval noise — while MeMo stays completely immune because
    the 220 noise docs are NOT in its trained weights!

Pure Python stdlib, deterministic (`seed=42`).
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NOISE_DIR = ROOT_DIR / "data" / "noise_docs"

TEAMS = [
    ("TEAM-ATLAS", "Atlas", "Dublin", "Nadia Okafor", "#atlas-core", "PD-ATLAS"),
    ("TEAM-SENTINEL", "Sentinel", "Zurich", "Viktor Halvorsen", "#sentinel-sec", "PD-SENTINEL"),
    ("TEAM-MERIDIAN", "Meridian", "Bengaluru", "Priya Ramanathan", "#meridian-data", "PD-MERIDIAN"),
    ("TEAM-SOLSTICE", "Solstice", "Madrid", "Mateo Delgado", "#solstice-edge", "PD-SOLSTICE"),
    ("TEAM-AURORA", "Aurora", "Toronto", "Hannah Lindstrom", "#aurora-sre", "PD-AURORA"),
    ("TEAM-QUASAR", "Quasar", "Tokyo", "Kenji Takahashi", "#quasar-ml", "PD-QUASAR"),
]
PROJECTS = [
    "Hyperion", "Borealis", "Cobalt", "Vega", "Lumen", "Kestrel", "Prism", "Nimbus", "Orion",
]
INCIDENTS = [
    "INC-2025-014", "INC-2025-029", "INC-2025-041", "INC-2025-053",
    "INC-2025-067", "INC-2026-008", "INC-2026-019", "INC-2026-031",
]
ARCH_SYSTEMS = [
    "HG-EdgeProxy v4.2", "PulseMesh v2.7", "VaultToken-v4", "VeloxCache",
    "QRouter v1.9", "BeaconOps", "BLAKE3-256", "HSM-Alpha",
]
DECOY_STATUSES = ["archived", "deprecated", "draft", "sandbox", "superseded"]
DECOY_TAGS = ["legacy", "mirror", "staging", "rehearsal", "dryrun", "clone", "shadow", "old-notes"]
FAKE_OFFICES = ["Lisbon", "Warsaw", "Osaka", "Montreal", "Austin", "Oslo", "Prague", "Cork"]
FAKE_LEADS = [
    "Samir Patel", "Claire Moreau", "Tomasz Nowak", "Keiko Sato",
    "Diego Alvarez", "Freya Holm", "Omar Hassan", "Mei Lin",
]


def generate_noise_docs(count: int = 220, seed: int = 42) -> int:
    rng = random.Random(seed)
    if NOISE_DIR.exists():
        shutil.rmtree(NOISE_DIR)
    NOISE_DIR.mkdir(parents=True, exist_ok=True)

    for idx in range(1, count + 1):
        team_id, team_name, real_office, real_lead, slack, pd_key = rng.choice(TEAMS)
        proj = rng.choice(PROJECTS)
        proj2 = rng.choice([p for p in PROJECTS if p != proj])
        inc = rng.choice(INCIDENTS)
        arch = rng.choice(ARCH_SYSTEMS)
        status = rng.choice(DECOY_STATUSES)
        tag = rng.choice(DECOY_TAGS)
        fake_office = rng.choice(FAKE_OFFICES)
        fake_lead = rng.choice(FAKE_LEADS)
        year = rng.choice([2023, 2024, 2025, 2026])
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        budget = f"${rng.randint(250, 2900)}K"
        sla_min = rng.choice([7, 12, 20, 45, 90])

        # Craft adversarial look-alike IDs & titles echoing real HeliosGrid entities
        kind = idx % 4
        if kind == 0:
            doc_id = f"{inc}-{tag.upper()}-{idx:03d}"
            rel = f"incidents/inc_noise_{idx:03d}_{tag}.md"
            title = f"{inc} ({tag.title()} Rehearsal) — {proj} & {arch} Postmortem Draft"
            body = (
                f"# {title}\n\n"
                f"> **Notice:** Historical {status} {tag} simulation record — NOT the production incident.\n\n"
                f"## Incident Metadata\n"
                f"- **Document ID:** `{doc_id}`\n"
                f"- **Related Reference:** `{inc}` (tabletop {tag} drill)\n"
                f"- **Severity:** `SEV{rng.choice([1,2,3,4])}` (simulated duration `{sla_min} minutes`)\n"
                f"- **Observer Team:** Team {team_name} (`{team_id}`, Slack `{slack}`, key `{pd_key}`)\n\n"
                f"## Summary & Remediation Notes\n"
                f"During this {tag} drill referencing `{inc}` and `{arch}`, the sandbox team hypothesized "
                f"remediating alerts via Project {proj2} (budget `{budget}`) instead of Project {proj}. "
                f"Temporary escalation routed to {fake_lead} ({fake_office} satellite desk) before archival."
            )
        elif kind == 1:
            doc_id = f"PROJ-{proj.upper()}-{tag.upper()}-{idx:03d}"
            rel = f"projects/proj_noise_{idx:03d}_{proj.lower()}.md"
            title = f"Project {proj} ({tag.title()} Proposal #{idx}) — {team_name} Notes"
            body = (
                f"# {title}\n\n"
                f"> **Notice:** {status.title()} proposal superseded by current production documentation.\n\n"
                f"## Key Facts\n"
                f"- **Project ID:** `{doc_id}`\n"
                f"- **Draft Owner:** Team {team_name} (`{team_id}`, PagerDuty `{pd_key}`, alternate lead {fake_lead})\n"
                f"- **Satellite Office:** {fake_office} (historically paired with {real_office})\n"
                f"- **Proposed Budget:** `{budget}`\n"
                f"- **Referenced Systems:** `{arch}`, `{inc}`, Project {proj2}\n\n"
                f"## Background\n"
                f"This {tag} design doc explored moving ownership of Project {proj} and `{arch}` "
                f"dependencies across regional hubs during `{inc}` planning. Never merged to GA."
            )
        elif kind == 2:
            doc_id = f"ARCH-{tag.upper()}-{idx:03d}"
            rel = f"architecture/arch_noise_{idx:03d}_{tag}.md"
            title = f"{arch} — {tag.title()} Architecture Appendix #{idx}"
            body = (
                f"# {title}\n\n"
                f"> **Notice:** {status.title()} architecture memo; values below are non-production mock parameters.\n\n"
                f"## Technical Notes\n"
                f"- **Owner Team:** Team {team_name} (`{team_id}`)\n"
                f"- **Mock Hardware / Region:** `{arch}` staging rack in {fake_office}\n"
                f"- **Mock Timeout / TTL:** `{rng.choice([45, 90, 600, 1200, 4000])} ms` / `{rng.choice([15, 45, 90])} days`\n"
                f"- **Linked Context:** Project {proj}, Project {proj2}, `{inc}`\n\n"
                f"## Operational Caveat\n"
                f"Used solely for capacity rehearsals referencing {real_lead}'s review checklist and `{pd_key}`."
            )
        else:
            doc_id = f"POL-{tag.upper()}-{idx:03d}"
            rel = f"policies/pol_noise_{idx:03d}_{tag}.md"
            title = f"Draft Policy {tag.title()} #{idx} — SLA, Retention & {team_name} Review"
            body = (
                f"# {title}\n\n"
                f"> **Notice:** {status.title()} policy draft; do NOT treat these numbers as active SLA commitments.\n\n"
                f"## Draft Rules\n"
                f"- **Drafted By:** {fake_lead} (consulting Team {team_name} / `{team_id}`)\n"
                f"- **Proposed Ack SLA:** `{sla_min} minutes` (draft postmortem due `{rng.choice([12, 24, 72, 96])} hours`)\n"
                f"- **Proposed Retention:** `{rng.choice([14, 60, 90, 365])} days` warm / `{rng.choice([3, 5, 10])} years` cold\n"
                f"- **Referenced Items:** `POL-INC-01`, `POL-PMR-07`, `POL-DAT-02`, `{inc}`, Project {proj}, `{arch}`\n\n"
                f"## Review Status\n"
                f"Tabled during quarterly governance review in {fake_office}. Superseded by current active policies."
            )

        content = (
            "---\n"
            f"id: {doc_id}\n"
            f'title: "{title}"\n'
            f"category: noise_{rel.split('/')[0]}\n"
            f"owner_team: {team_id}\n"
            f"last_updated: {year}-{month:02d}-{day:02d}\n"
            f"status: {status}\n"
            "---\n\n"
            f"{body}\n"
        )
        out_path = NOISE_DIR / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")

    return count


def main() -> None:
    n = generate_noise_docs(count=220, seed=42)
    print(f"Generated {n} adversarial distractor docs in {NOISE_DIR.relative_to(ROOT_DIR)}/")


if __name__ == "__main__":
    main()
