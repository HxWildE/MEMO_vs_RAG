---
id: PROJ-HYPERION
title: "Project Hyperion — Zero-Downtime Scheduler v3"
category: projects
owner_team: TEAM-ATLAS
last_updated: 2026-10-28
status: GA
related_docs: [TEAM-ATLAS, ARCH-SCHEDULER, INC-2026-008]
---

# Project Hyperion — Zero-Downtime Scheduler v3

## Summary
Project Hyperion replaced HeliosGrid's legacy single-leader scheduler with a horizontally sharded, zero-downtime placement platform built on the [Scheduler Bin-Packing Engine](../architecture/arch_scheduler_engine.md).

## Key Facts
- **Project ID:** `PROJ-HYPERION`
- **Internal Codename:** `HYP-3`
- **Owner Team:** [Team Atlas](../teams/team_atlas.md)
- **Status:** GA (General Availability since `2025-11-18`)
- **Annual Budget:** `$1.85M` (expanded in Q4 2026)
- **Primary KPI:** Scheduling p99 latency `28 ms` (improved from `42 ms` in May 2026 and `190 ms` in v2)

## Architectural Notes
Hyperion coordinates shard leases using deterministic consistent hashing and enforces a `500 ms` control-loop reconciliation cycle. During upgrades, standby controllers warm in-memory affinity graphs before assuming traffic so running workloads experience zero dropped heartbeats.

## Remediation Link
Following [INC-2026-008: False Memory Pressure Evictions](../incidents/inc_2026_008_scheduler_eviction.md), Project Hyperion updated its cgroup telemetry parser to exclude reclaimable kernel page cache from active RSS calculations and raised the memory headroom reserve to `12%`.
