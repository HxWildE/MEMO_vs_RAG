---
id: PROJ-PRISM
title: "Project Prism — Semantic Log Indexer"
category: projects
owner_team: TEAM-MERIDIAN
last_updated: 2026-06-09
status: Beta
related_docs: [TEAM-MERIDIAN, ARCH-EVENTBUS, ARCH-MODELROUTER, ARCH-OBSERVABILITY, INC-2025-067, INC-2026-019]
---

# Project Prism — Semantic Log Indexer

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
