---
id: ARCH-SCHEDULER
title: "Scheduler Bin-Packing Engine"
category: architecture
owner_team: TEAM-ATLAS
last_updated: 2026-05-29
status: production
related_docs: [TEAM-ATLAS, PROJ-HYPERION, INC-2026-008]
---

# Scheduler Bin-Packing Engine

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
