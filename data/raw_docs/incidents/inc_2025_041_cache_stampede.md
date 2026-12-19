---
id: INC-2025-041
title: "INC-2025-041 — Thundering Herd on Billing Keys"
category: incidents
owner_team: TEAM-SOLSTICE
last_updated: 2025-07-21
status: resolved
related_docs: [TEAM-SOLSTICE, PROJ-VEGA, PROJ-LUMEN, ARCH-CACHE, POL-INC-01]
---

# INC-2025-041 — Thundering Herd on Billing Keys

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
