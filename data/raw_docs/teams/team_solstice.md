---
id: TEAM-SOLSTICE
title: "Team Solstice — Edge Compute & Routing"
category: teams
owner_team: TEAM-SOLSTICE
last_updated: 2026-06-14
status: active
related_docs: [PROJ-BOREALIS, PROJ-KESTREL, PROJ-VEGA, ARCH-GATEWAY, ARCH-CACHE]
---

# Team Solstice — Edge Compute & Routing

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
