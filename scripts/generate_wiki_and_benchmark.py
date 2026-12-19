#!/usr/bin/env python3
"""Deterministic generator for the HeliosGrid Systems Synthetic Company Wiki
and 50-question evaluation benchmark (Day 1 deliverable).

Outputs:
  - data/raw_docs/<category>/<doc>.md     (38 interconnected Markdown docs)
  - data/updated_docs/<category>/<doc>.md (10 updated docs for freshness testing)
  - data/eval_benchmark.json              (50 tagged benchmark questions)
  - data/corpus_manifest.json             (metadata + link graph summary)

Runs purely on the Python standard library and validates:
  - Exact document counts (38 raw, 10 updated)
  - Every internal Markdown link resolves to an existing document
  - Exact benchmark distribution (15 single_hop, 15 multi_hop, 10 unanswerable, 10 updated_fact)
  - Every source_docs and updated_doc_path entry exists
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DOCS_DIR = DATA_DIR / "raw_docs"
UPDATED_DOCS_DIR = DATA_DIR / "updated_docs"
BENCHMARK_PATH = DATA_DIR / "eval_benchmark.json"
MANIFEST_PATH = DATA_DIR / "corpus_manifest.json"


def _doc(
    rel_path: str,
    doc_id: str,
    title: str,
    category: str,
    owner_team: str,
    last_updated: str,
    status: str,
    related_docs: list[str],
    body: str,
) -> dict[str, Any]:
    related_yaml = ", ".join(related_docs)
    frontmatter = (
        "---\n"
        f"id: {doc_id}\n"
        f'title: "{title}"\n'
        f"category: {category}\n"
        f"owner_team: {owner_team}\n"
        f"last_updated: {last_updated}\n"
        f"status: {status}\n"
        f"related_docs: [{related_yaml}]\n"
        "---\n\n"
    )
    return {
        "rel_path": rel_path,
        "id": doc_id,
        "title": title,
        "category": category,
        "owner_team": owner_team,
        "last_updated": last_updated,
        "status": status,
        "related_docs": related_docs,
        "content": frontmatter + body.strip() + "\n",
    }


def build_raw_docs() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []

    # =========================================================================
    # TEAMS (6 docs)
    # =========================================================================
    docs.append(_doc(
        "teams/team_atlas.md", "TEAM-ATLAS", "Team Atlas — Core Control Plane",
        "teams", "TEAM-ATLAS", "2026-06-15", "active",
        ["PROJ-HYPERION", "PROJ-ORION", "ARCH-SCHEDULER", "INC-2026-008"],
        """# Team Atlas — Core Control Plane

## Overview
Team Atlas builds and operates the core orchestration control plane at HeliosGrid Systems, ensuring workloads are placed accurately, scaled cleanly, and configured safely across every compute cluster.

## Quick Facts
- **Team ID:** `TEAM-ATLAS`
- **Team Lead:** Nadia Okafor (Staff Engineer)
- **Primary Office:** Dublin
- **Headcount:** 14 engineers
- **Slack Channel:** `#atlas-core`
- **PagerDuty Escalation Key:** `PD-ATLAS`
- **Weekly Sync:** Tuesdays at 14:00 UTC

## Ownership & Systems
Team Atlas owns the following projects and core components:
- [Project Hyperion](../projects/proj_hyperion.md) (`HYP-3`), our zero-downtime Scheduler v3 initiative.
- [Project Orion](../projects/proj_orion.md) (`ORI-3`), the internal feature flag service used for tiered rollouts.
- [Scheduler Bin-Packing Engine](../architecture/arch_scheduler_engine.md), which executes container placement every 500 ms.

## Operational Interfaces
- Coordinates closely with [Team Aurora](team_aurora.md) during canary rollouts under the [Change Management Policy](../policies/pol_change_management.md).
- Investigated and remediated [INC-2026-008: False Memory Pressure Evictions](../incidents/inc_2026_008_scheduler_eviction.md) by tuning memory headroom reserves inside Project Hyperion.
- Follows the standard 7-day rotation described in the [On-Call Compensation Policy](../policies/pol_oncall_compensation.md).

## Hiring & Roadmap Notes
Team Atlas prioritizes distributed-systems fluency in Go and Rust. For the second half of 2026, the team is focused on multi-zone bin-packing fairness and reducing leader failover jitter during cluster upgrades.
""",
    ))

    docs.append(_doc(
        "teams/team_sentinel.md", "TEAM-SENTINEL", "Team Sentinel — Security & IAM",
        "teams", "TEAM-SENTINEL", "2026-06-10", "active",
        ["PROJ-COBALT", "ARCH-VAULT", "POL-SEC-04", "POL-VND-06", "INC-2025-053"],
        """# Team Sentinel — Security & IAM

## Overview
Team Sentinel safeguards HeliosGrid Systems through cryptographic identity management, immutable audit logging, access governance, and third-party vendor security reviews.

## Quick Facts
- **Team ID:** `TEAM-SENTINEL`
- **Team Lead:** Viktor Halvorsen (Principal Engineer)
- **Primary Office:** Zurich
- **Headcount:** 11 engineers
- **Slack Channel:** `#sentinel-sec`
- **PagerDuty Escalation Key:** `PD-SENTINEL`
- **Hardware Root Facility:** `HSM-Alpha` (Zurich Vault Cage B)

## Ownership & Systems
- [Project Cobalt](../projects/proj_cobalt.md) (`COB-1`), the Unified Audit Ledger capturing tamper-evident system events.
- [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) (`VaultToken-v4`), issuing short-lived workload certificates.
- [Access Control & Key Rotation Policy](../policies/pol_access_control.md) (`POL-SEC-04`), enforcing dual approval for break-glass sessions.
- [Vendor Security Policy](../policies/pol_vendor_security.md) (`POL-VND-06`), requiring annual SOC 2 Type II attestations.

## Incident Involvement
- Led root-cause remediation for [INC-2025-053: Short-lived CA Rotation Failure](../incidents/inc_2025_053_vault_cert_expiry.md) after NTP clock skew blocked renewals.
- Co-investigated [INC-2025-029: Audit Ledger Write Stall](../incidents/inc_2025_029_ledger_lag.md) alongside [Team Meridian](team_meridian.md).

## Escalation Rule
Any break-glass production escalation requires dual approval from both the affected team lead and the on-call engineer holding `PD-SENTINEL`.
""",
    ))

    docs.append(_doc(
        "teams/team_meridian.md", "TEAM-MERIDIAN", "Team Meridian — Data & Telemetry Pipeline",
        "teams", "TEAM-MERIDIAN", "2026-06-18", "active",
        ["PROJ-LUMEN", "PROJ-PRISM", "PROJ-NIMBUS", "ARCH-EVENTBUS", "ARCH-STORAGE", "POL-DAT-02"],
        """# Team Meridian — Data & Telemetry Pipeline

## Overview
Team Meridian builds the ingestion, billing, indexing, and long-term archival backbone for HeliosGrid Systems. Every meter event, customer log stream, and cold-storage snapshot passes through Meridian-operated pipelines.

## Quick Facts
- **Team ID:** `TEAM-MERIDIAN`
- **Team Lead:** Priya Ramanathan (Staff Engineer)
- **Primary Office:** Bengaluru
- **Headcount:** 16 engineers
- **Slack Channel:** `#meridian-data`
- **PagerDuty Escalation Key:** `PD-MERIDIAN`
- **On-Call Handoff Lead:** Rotates alphabetically every Monday

## Ownership & Systems
- [Project Lumen](../projects/proj_lumen.md) (`LUM-2`), Tenant Billing Engine v2.
- [Project Prism](../projects/proj_prism.md) (`PRI-1`), Semantic Log Indexer currently in Beta.
- [Project Nimbus](../projects/proj_nimbus.md) (`NIM-2`), Cold-Tier Archive Migrator.
- [Telemetry Event Bus](../architecture/arch_event_bus.md) (`PulseMesh v2.7`) and [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md).
- [Data Retention Policy](../policies/pol_data_retention.md) (`POL-DAT-02`).

## Cross-Team Dependencies
- Project Lumen depends on [VeloxCache](../architecture/arch_cache_fabric.md), operated by [Team Solstice](team_solstice.md), for billing prefix lookups.
- Project Prism invokes the [Multi-Tier Inference Router](../architecture/arch_model_router.md), operated by [Team Quasar](team_quasar.md), for embedding extraction.
- Meridian co-resolved [INC-2025-067](../incidents/inc_2025_067_event_bus_backlog.md) and [INC-2026-031](../incidents/inc_2026_031_archive_checksum.md).
""",
    ))

    docs.append(_doc(
        "teams/team_solstice.md", "TEAM-SOLSTICE", "Team Solstice — Edge Compute & Routing",
        "teams", "TEAM-SOLSTICE", "2026-06-14", "active",
        ["PROJ-BOREALIS", "PROJ-KESTREL", "PROJ-VEGA", "ARCH-GATEWAY", "ARCH-CACHE"],
        """# Team Solstice — Edge Compute & Routing

## Overview
Team Solstice operates HeliosGrid's global edge points of presence, traffic routing proxies, regional write-through caching layers, and lightweight customer edge agents.

## Quick Facts
- **Team ID:** `TEAM-SOLSTICE`
- **Team Lead:** Mateo Delgado (Senior Staff Engineer)
- **Primary Office:** Madrid
- **Headcount:** 13 engineers
- **Slack Channel:** `#solstice-edge`
- **PagerDuty Escalation Key:** `PD-SOLSTICE`
- **Primary Regional Hub:** `eu-central-2` (Frankfurt POP)

## Ownership & Systems
- [Project Borealis](../projects/proj_borealis.md) (`BOR-2`), Regional Failover Mesh achieving an 18-second RTO.
- [Project Kestrel](../projects/proj_kestrel.md) (`KES-1`), the 19 MB RSS Lightweight Edge Agent.
- [Project Vega](../projects/proj_vega.md) (`VEG-4`), the Adaptive Rate-Limiter protecting shared caches.
- [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) (`HG-EdgeProxy v4.2`) and [Regional Write-Through Cache](../architecture/arch_cache_fabric.md) (`VeloxCache`).

## Incident History
- Served as primary responder for [INC-2025-014: Edge DNS Flap in eu-central-2](../incidents/inc_2025_014_dns_flap.md).
- Built Project Vega directly in response to [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md), which impacted [Project Lumen](../projects/proj_lumen.md).

## Engineering Standards
All edge proxy upgrades must pass staged canary rollouts via [Project Orion](../projects/proj_orion.md) and comply with [POL-CHG-03](../policies/pol_change_management.md).
""",
    ))

    docs.append(_doc(
        "teams/team_aurora.md", "TEAM-AURORA", "Team Aurora — Customer Reliability & SRE",
        "teams", "TEAM-AURORA", "2026-06-20", "active",
        ["ARCH-OBSERVABILITY", "POL-INC-01", "POL-CHG-03", "POL-ONC-05", "POL-PMR-07"],
        """# Team Aurora — Customer Reliability & SRE

## Overview
Team Aurora anchors site reliability engineering at HeliosGrid Systems. The team runs the observability platform, coordinates SEV1/SEV2 incident response, stewards blameless postmortems, and owns release-safety policies.

## Quick Facts
- **Team ID:** `TEAM-AURORA`
- **Team Lead:** Hannah Lindstrom (Director of SRE)
- **Primary Office:** Toronto
- **Headcount:** 12 engineers
- **Slack Channel:** `#aurora-sre`
- **PagerDuty Escalation Key:** `PD-AURORA`
- **Postmortem Review Slot:** Thursdays at 15:00 UTC

## Ownership & Systems
- [Observability Stack](../architecture/arch_observability_stack.md) (`BeaconOps`) and paging gateway `PD-Bridge v2`.
- [Incident Severity & Escalation Policy](../policies/pol_incident_severity.md) (`POL-INC-01`).
- [Change Management & Canary Policy](../policies/pol_change_management.md) (`POL-CHG-03`).
- [On-Call Compensation Policy](../policies/pol_oncall_compensation.md) (`POL-ONC-05`).
- [Blameless Postmortem Standards](../policies/pol_postmortem_standards.md) (`POL-PMR-07`).

## Cross-Team Role
Team Aurora does not own customer-facing product features; instead, it pairs with [Team Atlas](team_atlas.md), [Team Sentinel](team_sentinel.md), [Team Meridian](team_meridian.md), [Team Solstice](team_solstice.md), and [Team Quasar](team_quasar.md) to drive error-budget accountability and enforce P0/P1 action-item SLAs after major outages.
""",
    ))

    docs.append(_doc(
        "teams/team_quasar.md", "TEAM-QUASAR", "Team Quasar — AI Inference & Model Ops",
        "teams", "TEAM-QUASAR", "2026-06-12", "active",
        ["ARCH-MODELROUTER", "PROJ-PRISM", "INC-2026-019"],
        """# Team Quasar — AI Inference & Model Ops

## Overview
Team Quasar manages internal ML inference infrastructure, model quantization workflows, GPU fleet utilization, and fallback routing logic powering semantic features across HeliosGrid Systems.

## Quick Facts
- **Team ID:** `TEAM-QUASAR`
- **Team Lead:** Kenji Takahashi (Staff ML Engineer)
- **Primary Office:** Tokyo
- **Headcount:** 9 engineers
- **Slack Channel:** `#quasar-ml`
- **PagerDuty Escalation Key:** `PD-QUASAR`
- **Primary GPU Cluster:** `qgpu-apac-01`

## Ownership & Systems
- [Multi-Tier Inference Router](../architecture/arch_model_router.md) (`QRouter v1.9`), which balances traffic between `hg-mini-4b` and `hg-pro-32b`.
- Internal prompt-safety regression suite run prior to every model-weight promotion.

## Cross-Team Collaboration
- Serves semantic indexing inference requests for [Project Prism](../projects/proj_prism.md), owned by [Team Meridian](team_meridian.md).
- Investigated [INC-2026-019: Inference Router Fallback Loop](../incidents/inc_2026_019_router_timeout.md) and added strict request-header validation before fallback retries.
- Escalates reliability incidents using the SLAs in [POL-INC-01](../policies/pol_incident_severity.md).
""",
    ))

    # =========================================================================
    # PROJECTS (9 docs)
    # =========================================================================
    docs.append(_doc(
        "projects/proj_hyperion.md", "PROJ-HYPERION", "Project Hyperion — Zero-Downtime Scheduler v3",
        "projects", "TEAM-ATLAS", "2026-05-29", "GA",
        ["TEAM-ATLAS", "ARCH-SCHEDULER", "INC-2026-008"],
        """# Project Hyperion — Zero-Downtime Scheduler v3

## Summary
Project Hyperion replaced HeliosGrid's legacy single-leader scheduler with a horizontally sharded, zero-downtime placement platform built on the [Scheduler Bin-Packing Engine](../architecture/arch_scheduler_engine.md).

## Key Facts
- **Project ID:** `PROJ-HYPERION`
- **Internal Codename:** `HYP-3`
- **Owner Team:** [Team Atlas](../teams/team_atlas.md)
- **Status:** GA (General Availability since `2025-11-18`)
- **Annual Budget:** `$1.4M`
- **Primary KPI:** Scheduling p99 latency `42 ms` (improved from `190 ms` in v2)

## Architectural Notes
Hyperion coordinates shard leases using deterministic consistent hashing and enforces a `500 ms` control-loop reconciliation cycle. During upgrades, standby controllers warm in-memory affinity graphs before assuming traffic so running workloads experience zero dropped heartbeats.

## Remediation Link
Following [INC-2026-008: False Memory Pressure Evictions](../incidents/inc_2026_008_scheduler_eviction.md), Project Hyperion updated its cgroup telemetry parser to exclude reclaimable kernel page cache from active RSS calculations and raised the memory headroom reserve to `12%`.
""",
    ))

    docs.append(_doc(
        "projects/proj_borealis.md", "PROJ-BOREALIS", "Project Borealis — Regional Failover Mesh",
        "projects", "TEAM-SOLSTICE", "2026-04-11", "GA",
        ["TEAM-SOLSTICE", "ARCH-GATEWAY", "INC-2025-014"],
        """# Project Borealis — Regional Failover Mesh

## Summary
Project Borealis provides automated regional traffic draining and BGP Anycast failover across all HeliosGrid edge points of presence.

## Key Facts
- **Project ID:** `PROJ-BOREALIS`
- **Internal Codename:** `BOR-2`
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Status:** GA (General Availability since `2025-09-04`)
- **Annual Budget:** `$980K`
- **Primary KPI:** Regional failover Recovery Time Objective (RTO) of `18 seconds`

## How It Works
Health probes running inside [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) publish signed quorum scores every 2 seconds. If fewer than 75% of probes confirm regional health across two consecutive windows, Borealis withdraws the affected Anycast prefix and routes customers to the nearest healthy POP.

## Remediation Link
Borealis was fast-tracked after [INC-2025-014: Edge DNS Flap in eu-central-2](../incidents/inc_2025_014_dns_flap.md) exposed stale health-check TTL caching during partial packet loss.
""",
    ))

    docs.append(_doc(
        "projects/proj_cobalt.md", "PROJ-COBALT", "Project Cobalt — Unified Audit Ledger",
        "projects", "TEAM-SENTINEL", "2026-03-19", "GA",
        ["TEAM-SENTINEL", "ARCH-VAULT", "INC-2025-029", "POL-DAT-02"],
        """# Project Cobalt — Unified Audit Ledger

## Summary
Project Cobalt is HeliosGrid's cryptographically signed, append-only audit ledger recording authentication events, IAM policy changes, and break-glass session approvals.

## Key Facts
- **Project ID:** `PROJ-COBALT`
- **Internal Codename:** `COB-1`
- **Owner Team:** [Team Sentinel](../teams/team_sentinel.md)
- **Status:** GA (General Availability since `2025-08-12`)
- **Annual Budget:** `$820K`
- **Primary KPI:** Immutable write throughput of `48,000 events/sec`

## Dependencies & Retention
- Every ledger batch is signed by workload keys obtained from [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) (`VaultToken-v4`).
- Under [Data Retention Policy POL-DAT-02](../policies/pol_data_retention.md), Cobalt audit logs are archived into cold storage for `7 years` via [Project Nimbus](proj_nimbus.md).

## Remediation Link
Cobalt's partitioned write pipeline eliminated shard `0x07` lock contention first seen during [INC-2025-029: Audit Ledger Write Stall](../incidents/inc_2025_029_ledger_lag.md).
""",
    ))

    docs.append(_doc(
        "projects/proj_vega.md", "PROJ-VEGA", "Project Vega — Adaptive Rate-Limiter",
        "projects", "TEAM-SOLSTICE", "2026-06-05", "Beta",
        ["TEAM-SOLSTICE", "ARCH-CACHE", "ARCH-GATEWAY", "INC-2025-041"],
        """# Project Vega — Adaptive Rate-Limiter

## Summary
Project Vega enforces distributed, latency-aware token-bucket rate limits at the edge proxy and regional cache layers to absorb sudden burst traffic without cascading retries.

## Key Facts
- **Project ID:** `PROJ-VEGA`
- **Internal Codename:** `VEG-4`
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Status:** Beta (target GA `2027-02-15`)
- **Annual Budget:** `$540K`
- **Primary KPI:** Token-bucket sync drift `< 12 ms` across POP clusters

## Architecture Integration
- Invoked directly as an inline hook inside [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md).
- Adds randomized TTL jitter and single-flight request coalescing in front of [VeloxCache](../architecture/arch_cache_fabric.md).

## Remediation Link
Project Vega was chartered directly after [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md) saturated billing key reads during a synchronized cache expiration event.
""",
    ))

    docs.append(_doc(
        "projects/proj_lumen.md", "PROJ-LUMEN", "Project Lumen — Tenant Billing Engine v2",
        "projects", "TEAM-MERIDIAN", "2026-04-28", "GA",
        ["TEAM-MERIDIAN", "ARCH-CACHE", "INC-2025-041"],
        """# Project Lumen — Tenant Billing Engine v2

## Summary
Project Lumen aggregates per-tenant compute, egress, and inference usage into reconciled hourly billing records and customer invoices.

## Key Facts
- **Project ID:** `PROJ-LUMEN`
- **Internal Codename:** `LUM-2`
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Status:** GA (General Availability since `2025-06-30`)
- **Annual Budget:** `$1.1M`
- **Primary KPI:** Invoicing accuracy `99.98%` (audited quarterly)

## Runtime Dependencies
Lumen reads hot pricing-plan metadata from [VeloxCache](../architecture/arch_cache_fabric.md) under the namespaced key prefix `bill:v2:`. Raw metering events arrive via the [Telemetry Event Bus](../architecture/arch_event_bus.md).

## Incident Exposure
During [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md), all `bill:v2:` entries expired within the same second, pushing downstream database CPU to 99% and triggering a 34-minute SEV1 outage. Mitigation now relies on [Project Vega](proj_vega.md) request coalescing.
""",
    ))

    docs.append(_doc(
        "projects/proj_kestrel.md", "PROJ-KESTREL", "Project Kestrel — Lightweight Edge Agent",
        "projects", "TEAM-SOLSTICE", "2026-05-02", "GA",
        ["TEAM-SOLSTICE", "ARCH-GATEWAY", "ARCH-VAULT", "INC-2025-053"],
        """# Project Kestrel — Lightweight Edge Agent

## Summary
Project Kestrel is the single-binary Rust agent deployed on customer edge appliances to maintain mutual-TLS tunnels, report health metrics, and stream local configuration deltas.

## Key Facts
- **Project ID:** `PROJ-KESTREL`
- **Internal Codename:** `KES-1`
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Status:** GA (General Availability since `2026-01-22`)
- **Annual Budget:** `$610K`
- **Primary KPI:** Steady-state memory footprint `19 MB` RSS

## Connectivity & Identity
- Connects outbound to [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) on dedicated mTLS port `8443`.
- Renews short-lived client certificates automatically from [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) (`VaultToken-v4`).

## Incident History
Certificate renewals silently stalled across 640 edge nodes during [INC-2025-053: Short-lived CA Rotation Failure](../incidents/inc_2025_053_vault_cert_expiry.md) due to signer clock skew. Kestrel v1.4 added dual-trust overlap verification and exponential jitter on renewals.
""",
    ))

    docs.append(_doc(
        "projects/proj_prism.md", "PROJ-PRISM", "Project Prism — Semantic Log Indexer",
        "projects", "TEAM-MERIDIAN", "2026-06-09", "Beta",
        ["TEAM-MERIDIAN", "ARCH-EVENTBUS", "ARCH-MODELROUTER", "ARCH-OBSERVABILITY", "INC-2025-067", "INC-2026-019"],
        """# Project Prism — Semantic Log Indexer

## Summary
Project Prism consumes structured and unstructured platform logs, compresses repetitive stack traces into vector-searchable clusters, and surfaces anomaly summaries inside BeaconOps.

## Key Facts
- **Project ID:** `PROJ-PRISM`
- **Internal Codename:** `PRI-1`
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Status:** Beta (target GA `2027-03-10`)
- **Annual Budget:** `$760K`
- **Primary KPI:** Log storage compression ratio `6.4x`

## Data Flow
1. Reads raw streams from [Telemetry Event Bus](../architecture/arch_event_bus.md) (`PulseMesh v2.7`).
2. Sends batch summarization requests to [Multi-Tier Inference Router](../architecture/arch_model_router.md) (`QRouter v1.9`), operated by [Team Quasar](../teams/team_quasar.md).
3. Publishes indexed cluster summaries into [Observability Stack](../architecture/arch_observability_stack.md) (`BeaconOps`).

## Incident History
- Beta worker GC pauses triggered [INC-2025-067: Consumer Group Rebalance Storm](../incidents/inc_2025_067_event_bus_backlog.md).
- Malformed batch headers sent by Prism v0.8 triggered the recursive retry loop in [INC-2026-019: Inference Router Fallback Loop](../incidents/inc_2026_019_router_timeout.md).
""",
    ))

    docs.append(_doc(
        "projects/proj_nimbus.md", "PROJ-NIMBUS", "Project Nimbus — Cold-Tier Archive Migrator",
        "projects", "TEAM-MERIDIAN", "2026-05-19", "GA",
        ["TEAM-MERIDIAN", "ARCH-STORAGE", "POL-DAT-02", "INC-2026-031"],
        """# Project Nimbus — Cold-Tier Archive Migrator

## Summary
Project Nimbus automates tier transitions across HeliosGrid's NVMe hot stores, warm object buckets, and immutable cold-archive vaults while verifying end-to-end cryptographic integrity.

## Key Facts
- **Project ID:** `PROJ-NIMBUS`
- **Internal Codename:** `NIM-2`
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Status:** GA (General Availability since `2025-10-09`)
- **Annual Budget:** `$490K`
- **Primary KPI:** Monthly storage cost savings of `$64,000/month`

## Compliance & Verification
- Implements lifecycle transitions defined in [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md) using `BLAKE3-256` manifest digests.
- Enforces retention and hard-purge schedules required by [Data Retention Policy POL-DAT-02](../policies/pol_data_retention.md), including `7 years` cold retention for [Project Cobalt](proj_cobalt.md) audit logs.

## Remediation Link
After [INC-2026-031: Cold-Tier Manifest Checksum Drift](../incidents/inc_2026_031_archive_checksum.md), Nimbus added atomic two-phase manifest commits so partial multipart retries never publish unverified hashes.
""",
    ))

    docs.append(_doc(
        "projects/proj_orion.md", "PROJ-ORION", "Project Orion — Internal Feature Flag Service",
        "projects", "TEAM-ATLAS", "2026-03-04", "GA",
        ["TEAM-ATLAS", "POL-CHG-03"],
        """# Project Orion — Internal Feature Flag Service

## Summary
Project Orion provides deterministic percentage-based feature flags, tenant allowlists, and instant kill-switches for every production microservice at HeliosGrid Systems.

## Key Facts
- **Project ID:** `PROJ-ORION`
- **Internal Codename:** `ORI-3`
- **Owner Team:** [Team Atlas](../teams/team_atlas.md)
- **Status:** GA (General Availability since `2025-04-17`)
- **Annual Budget:** `$310K`
- **Primary KPI:** Global flag propagation p95 latency `310 ms`

## Governance Integration
Under the [Change Management & Canary Policy](../policies/pol_change_management.md) (`POL-CHG-03`), every Tier-1 service deployment must be gated by an Orion flag supporting instant rollback through the `1% -> 10% -> 50% -> 100%` canary stages. Flags stale for more than 90 days trigger automated Jira cleanup reminders.
""",
    ))

    # =========================================================================
    # ARCHITECTURE (8 docs)
    # =========================================================================
    docs.append(_doc(
        "architecture/arch_gateway_proxy.md", "ARCH-GATEWAY", "Edge Gateway Proxy (HG-EdgeProxy v4.2)",
        "architecture", "TEAM-SOLSTICE", "2026-05-22", "production",
        ["TEAM-SOLSTICE", "PROJ-BOREALIS", "PROJ-KESTREL", "PROJ-VEGA", "INC-2025-014"],
        """# Edge Gateway Proxy (`HG-EdgeProxy v4.2`)

## Overview
`HG-EdgeProxy v4.2` is a hardened Rust/Envoy fork terminating all inbound customer HTTPS traffic and outbound edge-agent tunnels across HeliosGrid's global points of presence.

## Technical Specifications
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Public TLS Port:** `443` (TLS 1.3 only, HTTP/3 enabled)
- **Edge Agent mTLS Port:** `8443` (used exclusively by [Project Kestrel](../projects/proj_kestrel.md))
- **Primary Regional Hub:** `eu-central-2` (Frankfurt POP)
- **Rate-Limit Hook:** Inline gRPC callout to [Project Vega](../projects/proj_vega.md)
- **Failover Controller:** [Project Borealis](../projects/proj_borealis.md)

## Design Notes
Health check scores are published every 2 seconds to Borealis quorum coordinators. During [INC-2025-014](../incidents/inc_2025_014_dns_flap.md), cached DNS probe responses masked packet loss in `eu-central-2`; v4.2 disabled negative probe caching and added active TCP-reset detection.
""",
    ))

    docs.append(_doc(
        "architecture/arch_event_bus.md", "ARCH-EVENTBUS", "Telemetry Event Bus (PulseMesh v2.7)",
        "architecture", "TEAM-MERIDIAN", "2026-06-01", "production",
        ["TEAM-MERIDIAN", "PROJ-PRISM", "PROJ-LUMEN", "ARCH-OBSERVABILITY", "INC-2025-067"],
        """# Telemetry Event Bus (`PulseMesh v2.7`)

## Overview
`PulseMesh v2.7` is the high-throughput distributed message broker decoupling telemetry producers from downstream billing, indexing, and alerting consumers.

## Technical Specifications
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Topic Partitions (default):** `128`
- **Replication Factor:** `3` across distinct availability zones
- **Replay Retention Buffer:** `72 hours`
- **Maximum Single Payload:** `256 KB`
- **Consumer Session Timeout:** `15 seconds`

## Primary Consumers
- [Project Lumen](../projects/proj_lumen.md) ingests usage metering topics for hourly billing.
- [Project Prism](../projects/proj_prism.md) consumes structured application log topics.
- [Observability Stack](../architecture/arch_observability_stack.md) (`BeaconOps`) subscribes to real-time metric streams.

## Operational Lesson
In [INC-2025-067](../incidents/inc_2025_067_event_bus_backlog.md), worker garbage-collection pauses exceeded the `15 seconds` consumer session timeout, triggering a rebalance storm of 4.2M queued messages.
""",
    ))

    docs.append(_doc(
        "architecture/arch_storage_tiering.md", "ARCH-STORAGE", "Storage Tiering Hierarchy",
        "architecture", "TEAM-MERIDIAN", "2026-05-25", "production",
        ["TEAM-MERIDIAN", "PROJ-NIMBUS", "POL-DAT-02", "INC-2026-031"],
        """# Storage Tiering Hierarchy

## Overview
HeliosGrid stores logs, metrics, backups, and compliance records across three cost-optimized storage tiers managed automatically by [Project Nimbus](../projects/proj_nimbus.md).

## Tier Specifications
| Tier | Backing Media | Window | Integrity Check |
| :--- | :--- | :--- | :--- |
| **Hot** | Local `NVMe` | `30 days` | CRC32C inline |
| **Warm** | Object `S3-IA` | `180 days` | `BLAKE3-256` manifest |
| **Cold** | `Glacier-Deep` | `7 years` (audit logs) | `BLAKE3-256` dual-verified |

- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Checksum Algorithm:** `BLAKE3-256`
- **Policy Reference:** [Data Retention Policy POL-DAT-02](../policies/pol_data_retention.md)

## Known Safeguard
Following [INC-2026-031: Cold-Tier Manifest Checksum Drift](../incidents/inc_2026_031_archive_checksum.md), objects cannot transition to Glacier-Deep until a two-phase manifest commit matches source and destination `BLAKE3-256` digests.
""",
    ))

    docs.append(_doc(
        "architecture/arch_identity_vault.md", "ARCH-VAULT", "Identity Vault & Token Broker (VaultToken-v4)",
        "architecture", "TEAM-SENTINEL", "2026-05-11", "production",
        ["TEAM-SENTINEL", "PROJ-COBALT", "PROJ-KESTREL", "POL-SEC-04", "INC-2025-053"],
        """# Identity Vault & Token Broker (`VaultToken-v4`)

## Overview
`VaultToken-v4` is HeliosGrid's internal certificate authority and short-lived token broker. Services authenticate via workload identity attestations rather than static long-lived secrets.

## Technical Specifications
- **Owner Team:** [Team Sentinel](../teams/team_sentinel.md)
- **Short-Lived Leaf Certificate TTL:** `12 hours`
- **Intermediate CA Rotation Window:** every `90 days`
- **Hardware Root Module:** `HSM-Alpha` (Zurich Vault Cage B)
- **Clock-Skew Tolerance:** `30 seconds` (tightened after [INC-2025-053](../incidents/inc_2025_053_vault_cert_expiry.md))

## Key Consumers
- [Project Cobalt](../projects/proj_cobalt.md) signs audit ledger batches using VaultToken-v4 keys.
- [Project Kestrel](../projects/proj_kestrel.md) renews mutual-TLS client certificates against port `8443` flows.
- Governed by [Access Control & Key Rotation Policy](../policies/pol_access_control.md) (`POL-SEC-04`).
""",
    ))

    docs.append(_doc(
        "architecture/arch_scheduler_engine.md", "ARCH-SCHEDULER", "Scheduler Bin-Packing Engine",
        "architecture", "TEAM-ATLAS", "2026-05-29", "production",
        ["TEAM-ATLAS", "PROJ-HYPERION", "INC-2026-008"],
        """# Scheduler Bin-Packing Engine

## Overview
The Scheduler Bin-Packing Engine assigns container workloads to compute nodes across HeliosGrid clusters while honoring anti-affinity zones, GPU tags, and memory headroom guarantees.

## Technical Specifications
- **Owner Team:** [Team Atlas](../teams/team_atlas.md)
- **Parent Project:** [Project Hyperion](../projects/proj_hyperion.md) (`HYP-3`)
- **Placement Algorithm:** `BestFit-Weighted v3`
- **Control Loop Interval:** `500 ms`
- **Memory Headroom Reserve:** `12%` (raised from `5%` after [INC-2026-008](../incidents/inc_2026_008_scheduler_eviction.md))

## Eviction Safeguard
Prior to January 2026, the engine counted reclaimable kernel page cache as active pod RSS, triggering 142 unnecessary evictions. It now reads `anon_rss` directly from cgroup v2 memory statistics before scoring eviction candidates.
""",
    ))

    docs.append(_doc(
        "architecture/arch_cache_fabric.md", "ARCH-CACHE", "Regional Write-Through Cache (VeloxCache)",
        "architecture", "TEAM-SOLSTICE", "2026-06-04", "production",
        ["TEAM-SOLSTICE", "PROJ-LUMEN", "PROJ-VEGA", "INC-2025-041"],
        """# Regional Write-Through Cache (`VeloxCache`)

## Overview
`VeloxCache` is HeliosGrid's low-latency regional write-through caching cluster shielding primary transactional databases from high-frequency configuration and pricing reads.

## Technical Specifications
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Cluster Size:** `24 nodes` per region
- **Eviction Policy:** `W-TinyLFU`
- **Default Key TTL:** `300 seconds`
- **Billing Namespace Prefix:** `bill:v2:` (owned by [Project Lumen](../projects/proj_lumen.md))
- **Stampede Protection:** [Project Vega](../projects/proj_vega.md) single-flight coalescing + 15% random TTL jitter

## Incident Note
Before random jitter was deployed, synchronized expiry of `bill:v2:` keys caused [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md).
""",
    ))

    docs.append(_doc(
        "architecture/arch_model_router.md", "ARCH-MODELROUTER", "Multi-Tier Inference Router (QRouter v1.9)",
        "architecture", "TEAM-QUASAR", "2026-06-12", "production",
        ["TEAM-QUASAR", "PROJ-PRISM", "INC-2026-019"],
        """# Multi-Tier Inference Router (`QRouter v1.9`)

## Overview
`QRouter v1.9` routes internal AI inference workloads across cost-efficient on-premises GPUs and higher-capacity fallback models while enforcing strict latency budgets and circuit breakers.

## Technical Specifications
- **Owner Team:** [Team Quasar](../teams/team_quasar.md)
- **Primary Model Tier:** `hg-mini-4b` (on-prem GPU cluster `qgpu-apac-01`)
- **Fallback Model Tier:** `hg-pro-32b`
- **Per-Request Timeout:** `2,500 ms`
- **Circuit Breaker Threshold:** `35%` error rate measured over a `30 seconds` sliding window
- **Primary Internal Caller:** [Project Prism](../projects/proj_prism.md)

## Safety Hardening
After [INC-2026-019: Inference Router Fallback Loop](../incidents/inc_2026_019_router_timeout.md), QRouter enforces `max_fallback_hops = 1` and rejects malformed batch headers with HTTP `400` instead of retrying the fallback tier.
""",
    ))

    docs.append(_doc(
        "architecture/arch_observability_stack.md", "ARCH-OBSERVABILITY", "Observability Stack (BeaconOps)",
        "architecture", "TEAM-AURORA", "2026-06-16", "production",
        ["TEAM-AURORA", "ARCH-EVENTBUS", "PROJ-PRISM", "POL-INC-01"],
        """# Observability Stack (`BeaconOps`)

## Overview
`BeaconOps` centralizes metrics, distributed traces, anomaly summaries, and automated PagerDuty alerts for every production service at HeliosGrid Systems.

## Technical Specifications
- **Owner Team:** [Team Aurora](../teams/team_aurora.md)
- **Metrics Retention Window:** `400 days`
- **Trace Sampling Rate:** `10%` baseline (`100%` on HTTP 5xx / error spans)
- **Alert Paging Bridge:** `PD-Bridge v2`
- **Upstream Event Feed:** [Telemetry Event Bus](../architecture/arch_event_bus.md) (`PulseMesh v2.7`)
- **Log Anomaly Feed:** [Project Prism](../projects/proj_prism.md)

## Alert Routing
Alerts map directly to SEV1–SEV4 response targets specified in the [Incident Severity Policy](../policies/pol_incident_severity.md) (`POL-INC-01`), dispatching to each team's escalation key (`PD-ATLAS`, `PD-SENTINEL`, `PD-MERIDIAN`, `PD-SOLSTICE`, `PD-AURORA`, or `PD-QUASAR`).
""",
    ))

    # =========================================================================
    # INCIDENTS (8 docs)
    # =========================================================================
    docs.append(_doc(
        "incidents/inc_2025_014_dns_flap.md", "INC-2025-014", "INC-2025-014 — Edge DNS Flap in eu-central-2",
        "incidents", "TEAM-SOLSTICE", "2025-03-02", "resolved",
        ["TEAM-SOLSTICE", "ARCH-GATEWAY", "PROJ-BOREALIS", "POL-INC-01"],
        """# INC-2025-014 — Edge DNS Flap in `eu-central-2`

## Incident Metadata
- **Incident ID:** `INC-2025-014`
- **Date:** `2025-02-19`
- **Severity:** `SEV1` (governed by [POL-INC-01](../policies/pol_incident_severity.md))
- **Duration:** `47 minutes`
- **Customer Impact:** `18.4%` of edge HTTPS requests failed or timed out in `eu-central-2`
- **Primary Responder Team:** [Team Solstice](../teams/team_solstice.md)

## Root Cause
Stale Anycast DNS health-check TTL caching inside [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) kept routing traffic to two degraded ingress nodes during transient packet loss in Frankfurt.

## Resolution & Follow-Up
Engineers manually drained the affected BGP prefix within 47 minutes. The permanent fix was delivered by [Project Borealis](../projects/proj_borealis.md) (`BOR-2`), introducing signed quorum probes and an 18-second automated regional failover RTO.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2025_029_ledger_lag.md", "INC-2025-029", "INC-2025-029 — Audit Ledger Write Stall",
        "incidents", "TEAM-SENTINEL", "2025-05-12", "resolved",
        ["TEAM-SENTINEL", "TEAM-MERIDIAN", "PROJ-COBALT", "ARCH-VAULT"],
        """# INC-2025-029 — Audit Ledger Write Stall

## Incident Metadata
- **Incident ID:** `INC-2025-029`
- **Date:** `2025-05-03`
- **Severity:** `SEV2`
- **Duration:** `62 minutes`
- **Peak Lag:** `91,000 events` queued behind lock contention
- **Primary Responder Team:** [Team Sentinel](../teams/team_sentinel.md) (assisted by [Team Meridian](../teams/team_meridian.md))

## Root Cause
A routine key rollover inside [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) coincided with peak audit traffic, causing mutex lock contention on ledger shard `0x07` while old signatures were re-verified synchronously.

## Resolution & Follow-Up
Zero audit records were lost. Operators paused non-critical schema compaction and restarted stuck writers. Permanent remediation shipped in [Project Cobalt](../projects/proj_cobalt.md) (`COB-1`) via lock-free partitioned batch writers reaching `48,000 events/sec`.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2025_041_cache_stampede.md", "INC-2025-041", "INC-2025-041 — Thundering Herd on Billing Keys",
        "incidents", "TEAM-SOLSTICE", "2025-07-21", "resolved",
        ["TEAM-SOLSTICE", "PROJ-VEGA", "PROJ-LUMEN", "ARCH-CACHE", "POL-INC-01"],
        """# INC-2025-041 — Thundering Herd on Billing Keys

## Incident Metadata
- **Incident ID:** `INC-2025-041`
- **Date:** `2025-07-14`
- **Severity:** `SEV1` (ack SLA: [POL-INC-01](../policies/pol_incident_severity.md))
- **Duration:** `34 minutes`
- **Peak Error Rate:** `61%` on billing-plan lookup endpoints
- **Impacted Service:** [Project Lumen](../projects/proj_lumen.md) (`LUM-2`)
- **Primary Responder Team:** [Team Solstice](../teams/team_solstice.md)

## Root Cause
All hot pricing keys under prefix `bill:v2:` inside [VeloxCache](../architecture/arch_cache_fabric.md) were pre-warmed simultaneously with an identical `300 seconds` TTL. When they expired in the same second, concurrent misses overwhelmed the primary billing database (99% CPU).

## Resolution & Follow-Up
Operators applied an emergency static snapshot fallback in Lumen to recover reads. The long-term fix is [Project Vega](../projects/proj_vega.md) (`VEG-4`), which adds single-flight request coalescing and 15% randomized TTL jitter.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2025_053_vault_cert_expiry.md", "INC-2025-053", "INC-2025-053 — Short-Lived CA Rotation Failure",
        "incidents", "TEAM-SENTINEL", "2025-10-05", "resolved",
        ["TEAM-SENTINEL", "ARCH-VAULT", "PROJ-KESTREL", "POL-INC-01"],
        """# INC-2025-053 — Short-Lived CA Rotation Failure

## Incident Metadata
- **Incident ID:** `INC-2025-053`
- **Date:** `2025-09-28`
- **Severity:** `SEV1`
- **Duration:** `51 minutes`
- **Affected Fleet:** `640` customer edge nodes running [Project Kestrel](../projects/proj_kestrel.md)
- **Primary Responder Team:** [Team Sentinel](../teams/team_sentinel.md)

## Root Cause
A misconfigured NTP pool caused `118 seconds` of forward clock skew on the secondary signer node inside [Identity Vault & Token Broker](../architecture/arch_identity_vault.md). Newly minted certificates appeared "not yet valid" to Kestrel agents, blocking mutual-TLS renewals on port `8443`.

## Resolution & Follow-Up
Sentinel forced immediate NTP resync, issued overlapped leaf certs valid for `12 hours`, and tightened VaultToken-v4's automated clock-skew abort alarm to `30 seconds`.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2025_067_event_bus_backlog.md", "INC-2025-067", "INC-2025-067 — Consumer Group Rebalance Storm",
        "incidents", "TEAM-MERIDIAN", "2025-12-14", "resolved",
        ["TEAM-MERIDIAN", "ARCH-EVENTBUS", "PROJ-PRISM"],
        """# INC-2025-067 — Consumer Group Rebalance Storm

## Incident Metadata
- **Incident ID:** `INC-2025-067`
- **Date:** `2025-12-06`
- **Severity:** `SEV2`
- **Duration:** `88 minutes`
- **Peak Backlog:** `4.2M messages` delayed on [Telemetry Event Bus](../architecture/arch_event_bus.md)
- **Primary Responder Team:** [Team Meridian](../teams/team_meridian.md)

## Root Cause
Stop-the-world garbage-collection pauses in early beta workers of [Project Prism](../projects/proj_prism.md) regularly exceeded `PulseMesh v2.7`'s `15 seconds` consumer session timeout. Each timeout kicked off a full rebalance across all `128` partitions, starving forward progress.

## Resolution & Follow-Up
Meridian capped Prism batch sizes at 500 log lines, switched workers to incremental GC, and moved log consumers onto an isolated consumer group separate from [Project Lumen](../projects/proj_lumen.md) billing topics.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2026_008_scheduler_eviction.md", "INC-2026-008", "INC-2026-008 — False Memory Pressure Evictions",
        "incidents", "TEAM-ATLAS", "2026-02-06", "resolved",
        ["TEAM-ATLAS", "PROJ-HYPERION", "ARCH-SCHEDULER"],
        """# INC-2026-008 — False Memory Pressure Evictions

## Incident Metadata
- **Incident ID:** `INC-2026-008`
- **Date:** `2026-01-30`
- **Severity:** `SEV2`
- **Duration:** `29 minutes`
- **Workloads Disrupted:** `142 pods` evicted unnecessarily
- **Primary Responder Team:** [Team Atlas](../teams/team_atlas.md)

## Root Cause
The [Scheduler Bin-Packing Engine](../architecture/arch_scheduler_engine.md) counted reclaimable Linux page cache as active pod memory usage (RSS). When nodes hit high disk read throughput, the scheduler misinterpreted cache growth as imminent OOM pressure and preempted healthy containers.

## Resolution & Follow-Up
Team Atlas shipped a cgroup v2 `anon_rss` fix under [Project Hyperion](../projects/proj_hyperion.md) (`HYP-3`) and raised the cluster memory headroom reserve from `5%` to `12%`.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2026_019_router_timeout.md", "INC-2026-019", "INC-2026-019 — Inference Router Fallback Loop",
        "incidents", "TEAM-QUASAR", "2026-03-18", "resolved",
        ["TEAM-QUASAR", "ARCH-MODELROUTER", "PROJ-PRISM"],
        """# INC-2026-019 — Inference Router Fallback Loop

## Incident Metadata
- **Incident ID:** `INC-2026-019`
- **Date:** `2026-03-11`
- **Severity:** `SEV3`
- **Duration:** `74 minutes`
- **Customer Impact:** Delayed log anomaly summaries inside BeaconOps (zero traffic loss)
- **Primary Responder Team:** [Team Quasar](../teams/team_quasar.md)

## Root Cause
An unvalidated batch header sent by [Project Prism](../projects/proj_prism.md) v0.8 failed validation on `hg-mini-4b`. [QRouter v1.9](../architecture/arch_model_router.md) treated the failure as a transient capacity error and retried `hg-pro-32b` recursively, multiplying queue depth until requests hit the `2,500 ms` timeout.

## Resolution & Follow-Up
Team Quasar introduced `max_fallback_hops = 1` and mapped malformed-input errors strictly to HTTP `400` with zero retries.
""",
    ))

    docs.append(_doc(
        "incidents/inc_2026_031_archive_checksum.md", "INC-2026-031", "INC-2026-031 — Cold-Tier Manifest Checksum Drift",
        "incidents", "TEAM-MERIDIAN", "2026-05-14", "resolved",
        ["TEAM-MERIDIAN", "PROJ-NIMBUS", "ARCH-STORAGE", "POL-DAT-02"],
        """# INC-2026-031 — Cold-Tier Manifest Checksum Drift

## Incident Metadata
- **Incident ID:** `INC-2026-031`
- **Date:** `2026-05-04`
- **Severity:** `SEV2`
- **Duration:** `115 minutes`
- **Scope:** `3,410 objects` quarantined (zero data loss)
- **Primary Responder Team:** [Team Meridian](../teams/team_meridian.md)

## Root Cause
A partial multipart upload retry inside [Project Nimbus](../projects/proj_nimbus.md) appended a stale chunk digest to the manifest before clearing the failed part hash, causing `BLAKE3-256` verification failures against [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md) rules.

## Resolution & Follow-Up
All `3,410` objects were rebuilt cleanly from warm `S3-IA` copies still within the `180 days` window defined by [POL-DAT-02](../policies/pol_data_retention.md). Nimbus now requires atomic two-phase manifest commits.
""",
    ))

    # =========================================================================
    # POLICIES (7 docs)
    # =========================================================================
    docs.append(_doc(
        "policies/pol_incident_severity.md", "POL-INC-01", "Incident Severity & Escalation SLAs (POL-INC-01)",
        "policies", "TEAM-AURORA", "2026-05-01", "active",
        ["TEAM-AURORA", "ARCH-OBSERVABILITY", "POL-PMR-07"],
        """# Incident Severity & Escalation SLAs (`POL-INC-01`)

## Owner
[Team Aurora](../teams/team_aurora.md) (`TEAM-AURORA`)

## Severity Matrix
| Severity | Ack SLA | Status Update Cadence | Trigger Criteria |
| :--- | :--- | :--- | :--- |
| **SEV1** | `5 minutes` | Every `15 minutes` | Production outage or >10% request failure |
| **SEV2** | `15 minutes` | Every `30 minutes` | Significant degradation or workaround required |
| **SEV3** | `4 hours` | Twice daily | Minor feature impact, non-critical lag |
| **SEV4** | `2 business days` | Weekly | Cosmetic or internal backlog issue |

## Executive Sponsor
All **SEV1** incidents automatically notify the SEV1 Executive Sponsor: **Elena Kowalski** (VP of Engineering).

## Post-Incident Requirements
Every SEV1 and SEV2 incident must produce a blameless postmortem following [POL-PMR-07](pol_postmortem_standards.md). Paging delivery is routed through `PD-Bridge v2` inside [BeaconOps](../architecture/arch_observability_stack.md).
""",
    ))

    docs.append(_doc(
        "policies/pol_data_retention.md", "POL-DAT-02", "Data Retention & Purge Rules (POL-DAT-02)",
        "policies", "TEAM-MERIDIAN", "2026-04-20", "active",
        ["TEAM-MERIDIAN", "ARCH-STORAGE", "PROJ-NIMBUS", "PROJ-COBALT"],
        """# Data Retention & Purge Rules (`POL-DAT-02`)

## Owner
[Team Meridian](../teams/team_meridian.md) (`TEAM-MERIDIAN`)

## Retention Schedule
- **Customer Telemetry (Hot NVMe):** `30 days`
- **Customer Telemetry (Warm S3-IA):** `180 days`
- **Security Audit Logs ([Project Cobalt](../projects/proj_cobalt.md), Cold Glacier-Deep):** `7 years`
- **PII Hard-Purge SLA (after verified deletion request):** `14 days`
- **Encrypted Backup Purge Grace Period:** `30 days`

## Enforcement
Lifecycle transitions and cryptographic verification are executed automatically by [Project Nimbus](../projects/proj_nimbus.md) following the [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md). Any retention exception requires written sign-off from both [Team Meridian](../teams/team_meridian.md) and [Team Sentinel](../teams/team_sentinel.md).
""",
    ))

    docs.append(_doc(
        "policies/pol_change_management.md", "POL-CHG-03", "Change Management & Canary Policy (POL-CHG-03)",
        "policies", "TEAM-AURORA", "2026-04-15", "active",
        ["TEAM-AURORA", "PROJ-ORION", "TEAM-ATLAS", "TEAM-SOLSTICE"],
        """# Change Management & Canary Policy (`POL-CHG-03`)

## Owner
[Team Aurora](../teams/team_aurora.md) (`TEAM-AURORA`)

## Canary Rollout Stages
All Tier-1 production services must roll out progressively through four mandatory stages:
`1% -> 10% -> 50% -> 100%`
- Minimum bake time per stage: `20 minutes`
- Automatic rollback triggers if error rate increases by >0.5% above baseline.

## Feature Flag Mandate
Every Tier-1 behavior change must ship behind a kill-switch managed by [Project Orion](../projects/proj_orion.md) (`ORI-3`), maintained by [Team Atlas](../teams/team_atlas.md).

## Holiday Freeze Window
A mandatory production change freeze is enforced annually from **December 18 through January 4** (`Dec 18 – Jan 4`). Only SEV1/SEV2 emergency fixes approved by the VP of Engineering may deploy during the freeze.
""",
    ))

    docs.append(_doc(
        "policies/pol_access_control.md", "POL-SEC-04", "RBAC, Break-Glass & Key Rotation (POL-SEC-04)",
        "policies", "TEAM-SENTINEL", "2026-05-08", "active",
        ["TEAM-SENTINEL", "ARCH-VAULT", "PROJ-COBALT"],
        """# RBAC, Break-Glass & Key Rotation (`POL-SEC-04`)

## Owner
[Team Sentinel](../teams/team_sentinel.md) (`TEAM-SENTINEL`)

## Core Requirements
- **MFA Standard:** Phishing-resistant `FIDO2` hardware security key required for all production access.
- **Static API Key Rotation:** Every `90 days` maximum (service-to-service workloads should migrate to [VaultToken-v4](../architecture/arch_identity_vault.md)).
- **Break-Glass Emergency Sessions:** Maximum duration of `60 minutes`, automatically revoked at expiry.
- **Dual Approval Requirement:** Break-glass activation requires explicit sign-off from both the owning team lead and the on-call engineer holding `PD-SENTINEL`.

## Auditability
Every privileged command and role elevation emits a signed immutable record to [Project Cobalt](../projects/proj_cobalt.md) within 5 seconds.
""",
    ))

    docs.append(_doc(
        "policies/pol_oncall_compensation.md", "POL-ONC-05", "On-Call Rotation & Compensation (POL-ONC-05)",
        "policies", "TEAM-AURORA", "2026-03-30", "active",
        ["TEAM-AURORA", "POL-INC-01"],
        """# On-Call Rotation & Compensation (`POL-ONC-05`)

## Owner
[Team Aurora](../teams/team_aurora.md) (`TEAM-AURORA`)

## Rotation Structure
- **Standard Rotation Length:** `7 days`
- **Minimum Rest Gap Between Rotations:** `21 days`
- **Weekly Handoff Meeting:** Mondays at `10:00 UTC`

## Stipends
- **Standard Weekday Rotation Stipend:** `$650` per week
- **Holiday Week Rotation Stipend:** `$900` per week (applies during the `Dec 18 – Jan 4` freeze window and designated regional public holidays)

## Expectations
Primary on-call engineers must meet the acknowledgement SLAs defined in [POL-INC-01](pol_incident_severity.md) and maintain a working hardware key complying with [POL-SEC-04](pol_access_control.md).
""",
    ))

    docs.append(_doc(
        "policies/pol_vendor_security.md", "POL-VND-06", "Third-Party Subprocessor Review (POL-VND-06)",
        "policies", "TEAM-SENTINEL", "2026-02-27", "active",
        ["TEAM-SENTINEL", "POL-SEC-04", "POL-DAT-02"],
        """# Third-Party Subprocessor Review (`POL-VND-06`)

## Owner
[Team Sentinel](../teams/team_sentinel.md) (`TEAM-SENTINEL`)

## Vendor Onboarding Requirements
- **Compliance Baseline:** Annual `SOC 2 Type II` attestation report required for all subprocessors touching customer metadata.
- **Tier-1 Review SLA:** `15 business days` from complete questionnaire submission to Sentinel approval.
- **Breach Notification Clause:** Vendors must notify HeliosGrid within `24 hours` of discovering any confirmed security incident affecting shared assets.
- **Data Purge Alignment:** Subprocessors must honor the deletion timelines established in [POL-DAT-02](pol_data_retention.md).
""",
    ))

    docs.append(_doc(
        "policies/pol_postmortem_standards.md", "POL-PMR-07", "Blameless Postmortem Standards (POL-PMR-07)",
        "policies", "TEAM-AURORA", "2026-05-01", "active",
        ["TEAM-AURORA", "POL-INC-01"],
        """# Blameless Postmortem Standards (`POL-PMR-07`)

## Owner
[Team Aurora](../teams/team_aurora.md) (`TEAM-AURORA`)

## Deliverables & Deadlines
- **Initial Postmortem Draft Due:** Within `48 hours` of SEV1 or SEV2 resolution.
- **P0 Action Item Remediation SLA:** `14 days`
- **P1 Action Item Remediation SLA:** `30 days`
- **Blameless Review Forum:** Thursdays at `15:00 UTC` (facilitated by Team Aurora).

## Culture & Principles
Postmortems focus strictly on systemic triggers, detection gaps, and automated guardrails rather than individual error. Every document cross-references the triggering severity tier from [POL-INC-01](pol_incident_severity.md) and tracks linked remediation projects (e.g., [Project Borealis](../projects/proj_borealis.md), [Project Vega](../projects/proj_vega.md)).
""",
    ))

    return docs


def build_updated_docs(raw_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 10 updated documents for the Day 5 knowledge-freshness test."""
    by_path = {d["rel_path"]: d["content"] for d in raw_docs}

    replacements: list[tuple[str, list[tuple[str, str]]]] = [
        (
            "teams/team_atlas.md",
            [
                ("last_updated: 2026-06-15", "last_updated: 2026-10-15"),
                ("**Team Lead:** Nadia Okafor (Staff Engineer)", "**Team Lead:** Devon Mercer (Staff Engineer, succeeding Nadia Okafor effective 2026-10-01)"),
                ("**Headcount:** 14 engineers", "**Headcount:** 17 engineers"),
            ],
        ),
        (
            "teams/team_quasar.md",
            [
                ("last_updated: 2026-06-12", "last_updated: 2026-10-20"),
                ("**Primary Office:** Tokyo", "**Primary Office:** Singapore (relocated from Tokyo effective 2026-10-01)"),
            ],
        ),
        (
            "projects/proj_hyperion.md",
            [
                ("last_updated: 2026-05-29", "last_updated: 2026-10-28"),
                ("**Annual Budget:** `$1.4M`", "**Annual Budget:** `$1.85M` (expanded in Q4 2026)"),
                ("Scheduling p99 latency `42 ms` (improved from `190 ms` in v2)", "Scheduling p99 latency `28 ms` (improved from `42 ms` in May 2026 and `190 ms` in v2)"),
            ],
        ),
        (
            "projects/proj_vega.md",
            [
                ("last_updated: 2026-06-05", "last_updated: 2026-11-05"),
                ("status: Beta", "status: GA"),
                ("**Status:** Beta (target GA `2027-02-15`)", "**Status:** GA (General Availability launched `2026-11-02`, ahead of original target)"),
            ],
        ),
        (
            "architecture/arch_identity_vault.md",
            [
                ("last_updated: 2026-05-11", "last_updated: 2026-11-01"),
                ("**Short-Lived Leaf Certificate TTL:** `12 hours`", "**Short-Lived Leaf Certificate TTL:** `6 hours` (tightened from 12 hours in November 2026)"),
            ],
        ),
        (
            "architecture/arch_model_router.md",
            [
                ("last_updated: 2026-06-12", "last_updated: 2026-11-10"),
                ("**Per-Request Timeout:** `2,500 ms`", "**Per-Request Timeout:** `1,800 ms` (lowered from 2,500 ms)"),
                ("**Circuit Breaker Threshold:** `35%` error rate", "**Circuit Breaker Threshold:** `25%` error rate"),
            ],
        ),
        (
            "architecture/arch_cache_fabric.md",
            [
                ("last_updated: 2026-06-04", "last_updated: 2026-11-08"),
                ("**Default Key TTL:** `300 seconds`", "**Default Key TTL:** `180 seconds` (reduced from 300 seconds)"),
            ],
        ),
        (
            "policies/pol_incident_severity.md",
            [
                ("last_updated: 2026-05-01", "last_updated: 2026-11-12"),
                ("| **SEV1** | `5 minutes` |", "| **SEV1** | `3 minutes` |"),
                ("**Elena Kowalski** (VP of Engineering)", "**Marcus Bennett** (VP of Engineering, replacing Elena Kowalski effective 2026-11-01)"),
            ],
        ),
        (
            "policies/pol_data_retention.md",
            [
                ("last_updated: 2026-04-20", "last_updated: 2026-11-03"),
                ("**PII Hard-Purge SLA (after verified deletion request):** `14 days`", "**PII Hard-Purge SLA (after verified deletion request):** `7 days` (halved from 14 days for stricter compliance)"),
            ],
        ),
        (
            "policies/pol_oncall_compensation.md",
            [
                ("last_updated: 2026-03-30", "last_updated: 2026-11-15"),
                ("**Standard Weekday Rotation Stipend:** `$650` per week", "**Standard Weekday Rotation Stipend:** `$800` per week"),
                ("**Holiday Week Rotation Stipend:** `$900` per week", "**Holiday Week Rotation Stipend:** `$1,100` per week"),
            ],
        ),
    ]

    updated: list[dict[str, Any]] = []
    for rel_path, pairs in replacements:
        assert rel_path in by_path, f"Missing base doc for update: {rel_path}"
        content = by_path[rel_path]
        for old, new in pairs:
            assert old in content, f"Replacement target not found in {rel_path}: {old!r}"
            content = content.replace(old, new)
        updated.append({"rel_path": rel_path, "content": content})
    return updated


def build_benchmark() -> list[dict[str, Any]]:
    """Return exactly 50 evaluation questions: 15 single_hop, 15 multi_hop,
    10 unanswerable, 10 updated_fact."""
    return [
        # ---------------- SINGLE-HOP (15) ----------------
        {
            "id": "SH-01",
            "type": "single_hop",
            "question": "Who is the team lead of Team Meridian and in which office are they based?",
            "expected_answer": "Priya Ramanathan is the team lead of Team Meridian, based in the Bengaluru office.",
            "source_docs": ["teams/team_meridian.md"],
            "hops": 1,
        },
        {
            "id": "SH-02",
            "type": "single_hop",
            "question": "What is the PagerDuty escalation key for Team Sentinel?",
            "expected_answer": "PD-SENTINEL",
            "source_docs": ["teams/team_sentinel.md"],
            "hops": 1,
        },
        {
            "id": "SH-03",
            "type": "single_hop",
            "question": "What is the internal codename and General Availability date of Project Borealis?",
            "expected_answer": "Codename BOR-2; GA date 2025-09-04.",
            "source_docs": ["projects/proj_borealis.md"],
            "hops": 1,
        },
        {
            "id": "SH-04",
            "type": "single_hop",
            "question": "What is the steady-state memory footprint of Project Kestrel's edge agent?",
            "expected_answer": "19 MB RSS.",
            "source_docs": ["projects/proj_kestrel.md"],
            "hops": 1,
        },
        {
            "id": "SH-05",
            "type": "single_hop",
            "question": "What immutable write throughput does Project Cobalt achieve?",
            "expected_answer": "48,000 events/sec.",
            "source_docs": ["projects/proj_cobalt.md"],
            "hops": 1,
        },
        {
            "id": "SH-06",
            "type": "single_hop",
            "question": "Which dedicated port does HG-EdgeProxy v4.2 use for Project Kestrel mTLS connections?",
            "expected_answer": "Port 8443.",
            "source_docs": ["architecture/arch_gateway_proxy.md"],
            "hops": 1,
        },
        {
            "id": "SH-07",
            "type": "single_hop",
            "question": "How many topic partitions and what replay retention buffer does PulseMesh v2.7 provide by default?",
            "expected_answer": "128 topic partitions and a 72-hour replay retention buffer.",
            "source_docs": ["architecture/arch_event_bus.md"],
            "hops": 1,
        },
        {
            "id": "SH-08",
            "type": "single_hop",
            "question": "Which checksum algorithm does HeliosGrid's Storage Tiering Hierarchy use for Warm and Cold tiers?",
            "expected_answer": "BLAKE3-256.",
            "source_docs": ["architecture/arch_storage_tiering.md"],
            "hops": 1,
        },
        {
            "id": "SH-09",
            "type": "single_hop",
            "question": "What eviction policy and cluster size per region does VeloxCache use?",
            "expected_answer": "W-TinyLFU eviction policy across 24 nodes per region.",
            "source_docs": ["architecture/arch_cache_fabric.md"],
            "hops": 1,
        },
        {
            "id": "SH-10",
            "type": "single_hop",
            "question": "What is the metrics retention window and error trace sampling rate in BeaconOps?",
            "expected_answer": "400 days metrics retention and 100% trace sampling on HTTP 5xx / error spans (10% baseline).",
            "source_docs": ["architecture/arch_observability_stack.md"],
            "hops": 1,
        },
        {
            "id": "SH-11",
            "type": "single_hop",
            "question": "How long did INC-2025-014 last and what percentage of edge HTTPS requests failed?",
            "expected_answer": "47 minutes duration, with 18.4% of edge HTTPS requests failing or timing out in eu-central-2.",
            "source_docs": ["incidents/inc_2025_014_dns_flap.md"],
            "hops": 1,
        },
        {
            "id": "SH-12",
            "type": "single_hop",
            "question": "How many objects were quarantined during INC-2026-031?",
            "expected_answer": "3,410 objects (with zero data loss).",
            "source_docs": ["incidents/inc_2026_031_archive_checksum.md"],
            "hops": 1,
        },
        {
            "id": "SH-13",
            "type": "single_hop",
            "question": "What are the mandatory annual holiday freeze dates in POL-CHG-03?",
            "expected_answer": "December 18 through January 4 (Dec 18 – Jan 4).",
            "source_docs": ["policies/pol_change_management.md"],
            "hops": 1,
        },
        {
            "id": "SH-14",
            "type": "single_hop",
            "question": "What is the maximum duration of a break-glass emergency session under POL-SEC-04?",
            "expected_answer": "60 minutes.",
            "source_docs": ["policies/pol_access_control.md"],
            "hops": 1,
        },
        {
            "id": "SH-15",
            "type": "single_hop",
            "question": "Within how many hours must a vendor notify HeliosGrid of a confirmed security breach under POL-VND-06?",
            "expected_answer": "24 hours.",
            "source_docs": ["policies/pol_vendor_security.md"],
            "hops": 1,
        },

        # ---------------- MULTI-HOP (15) ----------------
        {
            "id": "MH-01",
            "type": "multi_hop",
            "question": "Who is the lead and primary office of the team that owns the project remediating INC-2025-041?",
            "expected_answer": "INC-2025-041 is remediated by Project Vega, owned by Team Solstice, led by Mateo Delgado in Madrid.",
            "source_docs": [
                "incidents/inc_2025_041_cache_stampede.md",
                "projects/proj_vega.md",
                "teams/team_solstice.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-02",
            "type": "multi_hop",
            "question": "What is the PagerDuty escalation key of the team that owns the service impacted by INC-2025-041?",
            "expected_answer": "INC-2025-041 impacted Project Lumen, which is owned by Team Meridian (PagerDuty key PD-MERIDIAN).",
            "source_docs": [
                "incidents/inc_2025_041_cache_stampede.md",
                "projects/proj_lumen.md",
                "teams/team_meridian.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-03",
            "type": "multi_hop",
            "question": "What is the annual budget of the project that remediated INC-2026-008, and which Slack channel does its owning team use?",
            "expected_answer": "Project Hyperion ($1.4M annual budget), owned by Team Atlas (Slack channel #atlas-core).",
            "source_docs": [
                "incidents/inc_2026_008_scheduler_eviction.md",
                "projects/proj_hyperion.md",
                "teams/team_atlas.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-04",
            "type": "multi_hop",
            "question": "Which office houses the hardware root module used by the token broker that signs Project Cobalt's audit ledger batches?",
            "expected_answer": "Project Cobalt uses VaultToken-v4 (Identity Vault & Token Broker), whose hardware root HSM-Alpha is located in Zurich (Zurich Vault Cage B).",
            "source_docs": [
                "projects/proj_cobalt.md",
                "architecture/arch_identity_vault.md",
            ],
            "hops": 2,
        },
        {
            "id": "MH-05",
            "type": "multi_hop",
            "question": "What is the ack SLA and draft postmortem deadline for incidents of the same severity as INC-2025-014?",
            "expected_answer": "INC-2025-014 is a SEV1 incident; SEV1 requires a 5-minute ack SLA (POL-INC-01) and a postmortem draft within 48 hours of resolution (POL-PMR-07).",
            "source_docs": [
                "incidents/inc_2025_014_dns_flap.md",
                "policies/pol_incident_severity.md",
                "policies/pol_postmortem_standards.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-06",
            "type": "multi_hop",
            "question": "Which GPU cluster serves the primary model tier called by Project Prism?",
            "expected_answer": "Project Prism calls QRouter v1.9, whose primary tier hg-mini-4b runs on GPU cluster qgpu-apac-01 (owned by Team Quasar).",
            "source_docs": [
                "projects/proj_prism.md",
                "architecture/arch_model_router.md",
                "teams/team_quasar.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-07",
            "type": "multi_hop",
            "question": "How long are Project Cobalt's audit logs retained in cold storage, and which project executes that migration?",
            "expected_answer": "7 years in Glacier-Deep cold storage under POL-DAT-02, executed by Project Nimbus.",
            "source_docs": [
                "projects/proj_cobalt.md",
                "policies/pol_data_retention.md",
                "projects/proj_nimbus.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-08",
            "type": "multi_hop",
            "question": "What canary rollout stages govern Tier-1 deployments using Project Orion, and who leads the team that owns Orion?",
            "expected_answer": "POL-CHG-03 mandates 1% -> 10% -> 50% -> 100% canary stages (20 min bake each). Project Orion is owned by Team Atlas, led by Nadia Okafor.",
            "source_docs": [
                "projects/proj_orion.md",
                "policies/pol_change_management.md",
                "teams/team_atlas.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-09",
            "type": "multi_hop",
            "question": "Whose dual approval is required for a break-glass session affecting Project Lumen?",
            "expected_answer": "The owning team lead Priya Ramanathan (Team Meridian) plus the on-call engineer holding PD-SENTINEL (Team Sentinel).",
            "source_docs": [
                "projects/proj_lumen.md",
                "teams/team_meridian.md",
                "policies/pol_access_control.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-10",
            "type": "multi_hop",
            "question": "What consumer session timeout was exceeded in INC-2025-067, and which project's beta workers caused it?",
            "expected_answer": "The 15-second consumer session timeout in PulseMesh v2.7 was exceeded by GC pauses in Project Prism beta workers.",
            "source_docs": [
                "incidents/inc_2025_067_event_bus_backlog.md",
                "architecture/arch_event_bus.md",
                "projects/proj_prism.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-11",
            "type": "multi_hop",
            "question": "Which project provides the automated failover RTO designed after INC-2025-014, and what is that RTO?",
            "expected_answer": "Project Borealis (BOR-2), which achieves an 18-second regional failover RTO.",
            "source_docs": [
                "incidents/inc_2025_014_dns_flap.md",
                "projects/proj_borealis.md",
            ],
            "hops": 2,
        },
        {
            "id": "MH-12",
            "type": "multi_hop",
            "question": "How much monthly storage cost savings does the project remediating INC-2026-031 deliver?",
            "expected_answer": "INC-2026-031 is remediated by Project Nimbus, which delivers $64,000/month in storage savings.",
            "source_docs": [
                "incidents/inc_2026_031_archive_checksum.md",
                "projects/proj_nimbus.md",
            ],
            "hops": 2,
        },
        {
            "id": "MH-13",
            "type": "multi_hop",
            "question": "Which primary regional hub was impacted in INC-2025-014, and which Slack channel belongs to the team that operates that hub?",
            "expected_answer": "eu-central-2 (Frankfurt POP), operated by Team Solstice (#solstice-edge).",
            "source_docs": [
                "incidents/inc_2025_014_dns_flap.md",
                "teams/team_solstice.md",
            ],
            "hops": 2,
        },
        {
            "id": "MH-14",
            "type": "multi_hop",
            "question": "Which fallback model was hit recursively in INC-2026-019, and what is the primary office of the team that owns the router?",
            "expected_answer": "hg-pro-32b in QRouter v1.9, owned by Team Quasar (Tokyo office).",
            "source_docs": [
                "incidents/inc_2026_019_router_timeout.md",
                "architecture/arch_model_router.md",
                "teams/team_quasar.md",
            ],
            "hops": 3,
        },
        {
            "id": "MH-15",
            "type": "multi_hop",
            "question": "From which storage tier and retention window were the quarantined objects in INC-2026-031 rebuilt?",
            "expected_answer": "From warm S3-IA storage, which retains data for 180 days under POL-DAT-02.",
            "source_docs": [
                "incidents/inc_2026_031_archive_checksum.md",
                "policies/pol_data_retention.md",
                "architecture/arch_storage_tiering.md",
            ],
            "hops": 3,
        },

        # ---------------- UNANSWERABLE (10) ----------------
        {
            "id": "UN-01",
            "type": "unanswerable",
            "question": "What is Nadia Okafor's annual base salary at HeliosGrid Systems?",
            "expected_answer": "UNANSWERABLE — Employee salaries are not documented in the wiki.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-02",
            "type": "unanswerable",
            "question": "What is the Wi-Fi password for the Dublin office?",
            "expected_answer": "UNANSWERABLE — Office Wi-Fi credentials are not in the corpus.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-03",
            "type": "unanswerable",
            "question": "How much total revenue did HeliosGrid Systems generate in Q4 2025?",
            "expected_answer": "UNANSWERABLE — Company-wide revenue figures are not in the wiki.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-04",
            "type": "unanswerable",
            "question": "Which cloud vendor acquired HeliosGrid Systems' European subsidiary in 2026?",
            "expected_answer": "UNANSWERABLE — No acquisition is mentioned in the documentation.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-05",
            "type": "unanswerable",
            "question": "What is the name of Team Aurora's flagship project 'Project Eclipse'?",
            "expected_answer": "UNANSWERABLE — No 'Project Eclipse' exists in the corpus, and Team Aurora does not own customer-facing product projects.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-06",
            "type": "unanswerable",
            "question": "What GPU chip model and VRAM size are installed in cluster qgpu-apac-01?",
            "expected_answer": "UNANSWERABLE — Specific GPU hardware specs for qgpu-apac-01 are not documented.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-07",
            "type": "unanswerable",
            "question": "Who is the Chief Financial Officer (CFO) of HeliosGrid Systems?",
            "expected_answer": "UNANSWERABLE — The CFO is not named anywhere in the wiki.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-08",
            "type": "unanswerable",
            "question": "What was the exact financial SLA credit refunded to customers after INC-2025-041?",
            "expected_answer": "UNANSWERABLE — Dollar amounts of customer SLA refunds are not recorded.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-09",
            "type": "unanswerable",
            "question": "What programming language is the customer web dashboard frontend built with?",
            "expected_answer": "UNANSWERABLE — The web dashboard frontend stack is not described in the wiki.",
            "source_docs": [],
            "hops": 0,
        },
        {
            "id": "UN-10",
            "type": "unanswerable",
            "question": "What is the street address of the Zurich office building housing HSM-Alpha?",
            "expected_answer": "UNANSWERABLE — Only 'Zurich Vault Cage B' is documented, not the street address.",
            "source_docs": [],
            "hops": 0,
        },

        # ---------------- UPDATED_FACT (10) ----------------
        {
            "id": "UF-01",
            "type": "updated_fact",
            "question": "Who is the current team lead of Team Atlas and what is its headcount?",
            "old_answer": "Nadia Okafor (headcount: 14 engineers).",
            "updated_answer": "Devon Mercer (headcount: 17 engineers, effective 2026-10-01).",
            "expected_answer": "Devon Mercer (headcount: 17 engineers, effective 2026-10-01).",
            "source_docs": ["teams/team_atlas.md"],
            "updated_doc_path": "data/updated_docs/teams/team_atlas.md",
            "hops": 1,
        },
        {
            "id": "UF-02",
            "type": "updated_fact",
            "question": "Which city is Team Quasar's primary office currently located in?",
            "old_answer": "Tokyo.",
            "updated_answer": "Singapore (relocated from Tokyo effective 2026-10-01).",
            "expected_answer": "Singapore (relocated from Tokyo effective 2026-10-01).",
            "source_docs": ["teams/team_quasar.md"],
            "updated_doc_path": "data/updated_docs/teams/team_quasar.md",
            "hops": 1,
        },
        {
            "id": "UF-03",
            "type": "updated_fact",
            "question": "What is Project Hyperion's current annual budget and scheduling p99 latency?",
            "old_answer": "$1.4M annual budget; 42 ms scheduling p99 latency.",
            "updated_answer": "$1.85M annual budget; 28 ms scheduling p99 latency.",
            "expected_answer": "$1.85M annual budget; 28 ms scheduling p99 latency.",
            "source_docs": ["projects/proj_hyperion.md"],
            "updated_doc_path": "data/updated_docs/projects/proj_hyperion.md",
            "hops": 1,
        },
        {
            "id": "UF-04",
            "type": "updated_fact",
            "question": "What is the current release status of Project Vega?",
            "old_answer": "Beta (target GA 2027-02-15).",
            "updated_answer": "GA (General Availability launched 2026-11-02).",
            "expected_answer": "GA (General Availability launched 2026-11-02).",
            "source_docs": ["projects/proj_vega.md"],
            "updated_doc_path": "data/updated_docs/projects/proj_vega.md",
            "hops": 1,
        },
        {
            "id": "UF-05",
            "type": "updated_fact",
            "question": "What is the current short-lived leaf certificate TTL in VaultToken-v4?",
            "old_answer": "12 hours.",
            "updated_answer": "6 hours.",
            "expected_answer": "6 hours.",
            "source_docs": ["architecture/arch_identity_vault.md"],
            "updated_doc_path": "data/updated_docs/architecture/arch_identity_vault.md",
            "hops": 1,
        },
        {
            "id": "UF-06",
            "type": "updated_fact",
            "question": "What are the current per-request timeout and circuit breaker threshold in QRouter v1.9?",
            "old_answer": "2,500 ms timeout and 35% error rate circuit breaker threshold.",
            "updated_answer": "1,800 ms timeout and 25% error rate circuit breaker threshold.",
            "expected_answer": "1,800 ms timeout and 25% error rate circuit breaker threshold.",
            "source_docs": ["architecture/arch_model_router.md"],
            "updated_doc_path": "data/updated_docs/architecture/arch_model_router.md",
            "hops": 1,
        },
        {
            "id": "UF-07",
            "type": "updated_fact",
            "question": "What is the current default key TTL in VeloxCache?",
            "old_answer": "300 seconds.",
            "updated_answer": "180 seconds.",
            "expected_answer": "180 seconds.",
            "source_docs": ["architecture/arch_cache_fabric.md"],
            "updated_doc_path": "data/updated_docs/architecture/arch_cache_fabric.md",
            "hops": 1,
        },
        {
            "id": "UF-08",
            "type": "updated_fact",
            "question": "What is the current SEV1 acknowledgement SLA and who is the SEV1 Executive Sponsor in POL-INC-01?",
            "old_answer": "5 minutes ack SLA; Elena Kowalski.",
            "updated_answer": "3 minutes ack SLA; Marcus Bennett.",
            "expected_answer": "3 minutes ack SLA; Marcus Bennett.",
            "source_docs": ["policies/pol_incident_severity.md"],
            "updated_doc_path": "data/updated_docs/policies/pol_incident_severity.md",
            "hops": 1,
        },
        {
            "id": "UF-09",
            "type": "updated_fact",
            "question": "What is the current PII hard-purge SLA after a verified deletion request under POL-DAT-02?",
            "old_answer": "14 days.",
            "updated_answer": "7 days.",
            "expected_answer": "7 days.",
            "source_docs": ["policies/pol_data_retention.md"],
            "updated_doc_path": "data/updated_docs/policies/pol_data_retention.md",
            "hops": 1,
        },
        {
            "id": "UF-10",
            "type": "updated_fact",
            "question": "What are the current weekday and holiday week on-call stipends under POL-ONC-05?",
            "old_answer": "$650 weekday / $900 holiday week.",
            "updated_answer": "$800 weekday / $1,100 holiday week.",
            "expected_answer": "$800 weekday / $1,100 holiday week.",
            "source_docs": ["policies/pol_oncall_compensation.md"],
            "updated_doc_path": "data/updated_docs/policies/pol_oncall_compensation.md",
            "hops": 1,
        },
    ]


def validate_all(
    raw_docs: list[dict[str, Any]],
    updated_docs: list[dict[str, Any]],
    benchmark: list[dict[str, Any]],
) -> dict[str, Any]:
    assert 35 <= len(raw_docs) <= 40, f"Expected 35-40 raw docs, got {len(raw_docs)}"
    assert len(updated_docs) == 10, f"Expected 10 updated docs, got {len(updated_docs)}"

    link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+\.md)\)")
    raw_paths = {d["rel_path"] for d in raw_docs}
    total_links = 0
    broken_links: list[str] = []

    for d in raw_docs:
        src_path = RAW_DOCS_DIR / d["rel_path"]
        for target in link_pattern.findall(d["content"]):
            total_links += 1
            resolved = (src_path.parent / target).resolve()
            if not resolved.exists():
                broken_links.append(f"{d['rel_path']} -> {target}")

    assert not broken_links, f"Broken internal links found:\n" + "\n".join(broken_links)

    counts = Counter(q["type"] for q in benchmark)
    expected_counts = {
        "single_hop": 15,
        "multi_hop": 15,
        "unanswerable": 10,
        "updated_fact": 10,
    }
    assert dict(counts) == expected_counts, f"Bad benchmark counts: {dict(counts)}"
    assert len(benchmark) == 50

    for q in benchmark:
        for src in q["source_docs"]:
            assert src in raw_paths, f"Question {q['id']} cites missing doc {src}"
        if q["type"] == "updated_fact":
            upd_path = ROOT_DIR / q["updated_doc_path"]
            assert upd_path.exists(), f"Missing updated doc {upd_path} for {q['id']}"

    total_words = sum(len(d["content"].split()) for d in raw_docs)
    cat_counts = Counter(d["category"] for d in raw_docs)
    return {
        "company": "HeliosGrid Systems",
        "raw_doc_count": len(raw_docs),
        "updated_doc_count": len(updated_docs),
        "categories": dict(cat_counts),
        "total_internal_links": total_links,
        "total_words_approx": total_words,
        "benchmark_counts": dict(counts),
        "benchmark_total": len(benchmark),
    }


def main() -> None:
    if RAW_DOCS_DIR.exists():
        shutil.rmtree(RAW_DOCS_DIR)
    if UPDATED_DOCS_DIR.exists():
        shutil.rmtree(UPDATED_DOCS_DIR)

    raw_docs = build_raw_docs()
    for d in raw_docs:
        out_path = RAW_DOCS_DIR / d["rel_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(d["content"], encoding="utf-8")

    updated_docs = build_updated_docs(raw_docs)
    for d in updated_docs:
        out_path = UPDATED_DOCS_DIR / d["rel_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(d["content"], encoding="utf-8")

    benchmark = build_benchmark()
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.write_text(json.dumps(benchmark, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = validate_all(raw_docs, updated_docs, benchmark)
    MANIFEST_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== HeliosGrid Systems Wiki & Benchmark Generated ===")
    print(f"Raw docs:       {summary['raw_doc_count']} ({summary['categories']})")
    print(f"Updated docs:   {summary['updated_doc_count']} (in data/updated_docs/)")
    print(f"Internal links: {summary['total_internal_links']} (0 broken)")
    print(f"Approx words:   {summary['total_words_approx']:,}")
    print(f"Benchmark Qs:   {summary['benchmark_total']} ({summary['benchmark_counts']})")
    print(f"Saved:          {BENCHMARK_PATH.relative_to(ROOT_DIR)}")
    print(f"Saved:          {MANIFEST_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
