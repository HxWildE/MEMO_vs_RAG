---
id: TEAM-MERIDIAN
title: "Team Meridian — Data & Telemetry Pipeline"
category: teams
owner_team: TEAM-MERIDIAN
last_updated: 2026-06-18
status: active
related_docs: [PROJ-LUMEN, PROJ-PRISM, PROJ-NIMBUS, ARCH-EVENTBUS, ARCH-STORAGE, POL-DAT-02]
---

# Team Meridian — Data & Telemetry Pipeline

## Overview
Team Meridian builds the ingestion, billing, indexing, and long-term archival backbone for HeliosGrid Systems. Every meter event, customer log stream, and cold-storage snapshot passes through Meridian-operated pipelines.

## Quick Facts
- **Team ID:** `TEAM-MERIDIAN`
- **Team Lead:** Priya Ramanathan (Staff Engineer)
- **Primary Office:** Bengaluru
- **Headcount:** 16 engineers
- **Slack Channel:** `#meridian-data`
- **PagerDuty Escalation Key:** `PD-MERIDIAN`
- **On-Call Handoff Lead:** Rotates alphabetically every Monday

## Ownership & Systems
- [Project Lumen](../projects/proj_lumen.md) (`LUM-2`), Tenant Billing Engine v2.
- [Project Prism](../projects/proj_prism.md) (`PRI-1`), Semantic Log Indexer currently in Beta.
- [Project Nimbus](../projects/proj_nimbus.md) (`NIM-2`), Cold-Tier Archive Migrator.
- [Telemetry Event Bus](../architecture/arch_event_bus.md) (`PulseMesh v2.7`) and [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md).
- [Data Retention Policy](../policies/pol_data_retention.md) (`POL-DAT-02`).

## Cross-Team Dependencies
- Project Lumen depends on [VeloxCache](../architecture/arch_cache_fabric.md), operated by [Team Solstice](team_solstice.md), for billing prefix lookups.
- Project Prism invokes the [Multi-Tier Inference Router](../architecture/arch_model_router.md), operated by [Team Quasar](team_quasar.md), for embedding extraction.
- Meridian co-resolved [INC-2025-067](../incidents/inc_2025_067_event_bus_backlog.md) and [INC-2026-031](../incidents/inc_2026_031_archive_checksum.md).
