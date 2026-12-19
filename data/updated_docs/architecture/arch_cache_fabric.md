---
id: ARCH-CACHE
title: "Regional Write-Through Cache (VeloxCache)"
category: architecture
owner_team: TEAM-SOLSTICE
last_updated: 2026-11-08
status: production
related_docs: [TEAM-SOLSTICE, PROJ-LUMEN, PROJ-VEGA, INC-2025-041]
---

# Regional Write-Through Cache (`VeloxCache`)

## Overview
`VeloxCache` is HeliosGrid's low-latency regional write-through caching cluster shielding primary transactional databases from high-frequency configuration and pricing reads.

## Technical Specifications
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Cluster Size:** `24 nodes` per region
- **Eviction Policy:** `W-TinyLFU`
- **Default Key TTL:** `180 seconds` (reduced from 300 seconds)
- **Billing Namespace Prefix:** `bill:v2:` (owned by [Project Lumen](../projects/proj_lumen.md))
- **Stampede Protection:** [Project Vega](../projects/proj_vega.md) single-flight coalescing + 15% random TTL jitter

## Incident Note
Before random jitter was deployed, synchronized expiry of `bill:v2:` keys caused [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md).
