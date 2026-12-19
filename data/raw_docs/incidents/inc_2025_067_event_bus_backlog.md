---
id: INC-2025-067
title: "INC-2025-067 — Consumer Group Rebalance Storm"
category: incidents
owner_team: TEAM-MERIDIAN
last_updated: 2025-12-14
status: resolved
related_docs: [TEAM-MERIDIAN, ARCH-EVENTBUS, PROJ-PRISM]
---

# INC-2025-067 — Consumer Group Rebalance Storm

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
