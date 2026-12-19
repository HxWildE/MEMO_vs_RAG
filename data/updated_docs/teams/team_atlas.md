---
id: TEAM-ATLAS
title: "Team Atlas — Core Control Plane"
category: teams
owner_team: TEAM-ATLAS
last_updated: 2026-10-15
status: active
related_docs: [PROJ-HYPERION, PROJ-ORION, ARCH-SCHEDULER, INC-2026-008]
---

# Team Atlas — Core Control Plane

## Overview
Team Atlas builds and operates the core orchestration control plane at HeliosGrid Systems, ensuring workloads are placed accurately, scaled cleanly, and configured safely across every compute cluster.

## Quick Facts
- **Team ID:** `TEAM-ATLAS`
- **Team Lead:** Devon Mercer (Staff Engineer, succeeding Nadia Okafor effective 2026-10-01)
- **Primary Office:** Dublin
- **Headcount:** 17 engineers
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
