---
id: PROJ-VEGA
title: "Project Vega — Adaptive Rate-Limiter"
category: projects
owner_team: TEAM-SOLSTICE
last_updated: 2026-11-05
status: GA
related_docs: [TEAM-SOLSTICE, ARCH-CACHE, ARCH-GATEWAY, INC-2025-041]
---

# Project Vega — Adaptive Rate-Limiter

## Summary
Project Vega enforces distributed, latency-aware token-bucket rate limits at the edge proxy and regional cache layers to absorb sudden burst traffic without cascading retries.

## Key Facts
- **Project ID:** `PROJ-VEGA`
- **Internal Codename:** `VEG-4`
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Status:** GA (General Availability launched `2026-11-02`, ahead of original target)
- **Annual Budget:** `$540K`
- **Primary KPI:** Token-bucket sync drift `< 12 ms` across POP clusters

## Architecture Integration
- Invoked directly as an inline hook inside [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md).
- Adds randomized TTL jitter and single-flight request coalescing in front of [VeloxCache](../architecture/arch_cache_fabric.md).

## Remediation Link
Project Vega was chartered directly after [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md) saturated billing key reads during a synchronized cache expiration event.
