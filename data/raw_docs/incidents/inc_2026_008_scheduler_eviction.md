---
id: INC-2026-008
title: "INC-2026-008 — False Memory Pressure Evictions"
category: incidents
owner_team: TEAM-ATLAS
last_updated: 2026-02-06
status: resolved
related_docs: [TEAM-ATLAS, PROJ-HYPERION, ARCH-SCHEDULER]
---

# INC-2026-008 — False Memory Pressure Evictions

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
