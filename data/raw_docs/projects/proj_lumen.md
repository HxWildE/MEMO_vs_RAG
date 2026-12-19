---
id: PROJ-LUMEN
title: "Project Lumen — Tenant Billing Engine v2"
category: projects
owner_team: TEAM-MERIDIAN
last_updated: 2026-04-28
status: GA
related_docs: [TEAM-MERIDIAN, ARCH-CACHE, INC-2025-041]
---

# Project Lumen — Tenant Billing Engine v2

## Summary
Project Lumen aggregates per-tenant compute, egress, and inference usage into reconciled hourly billing records and customer invoices.

## Key Facts
- **Project ID:** `PROJ-LUMEN`
- **Internal Codename:** `LUM-2`
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Status:** GA (General Availability since `2025-06-30`)
- **Annual Budget:** `$1.1M`
- **Primary KPI:** Invoicing accuracy `99.98%` (audited quarterly)

## Runtime Dependencies
Lumen reads hot pricing-plan metadata from [VeloxCache](../architecture/arch_cache_fabric.md) under the namespaced key prefix `bill:v2:`. Raw metering events arrive via the [Telemetry Event Bus](../architecture/arch_event_bus.md).

## Incident Exposure
During [INC-2025-041: Thundering Herd on Billing Keys](../incidents/inc_2025_041_cache_stampede.md), all `bill:v2:` entries expired within the same second, pushing downstream database CPU to 99% and triggering a 34-minute SEV1 outage. Mitigation now relies on [Project Vega](proj_vega.md) request coalescing.
