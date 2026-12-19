---
id: PROJ-ORION
title: "Project Orion — Internal Feature Flag Service"
category: projects
owner_team: TEAM-ATLAS
last_updated: 2026-03-04
status: GA
related_docs: [TEAM-ATLAS, POL-CHG-03]
---

# Project Orion — Internal Feature Flag Service

## Summary
Project Orion provides deterministic percentage-based feature flags, tenant allowlists, and instant kill-switches for every production microservice at HeliosGrid Systems.

## Key Facts
- **Project ID:** `PROJ-ORION`
- **Internal Codename:** `ORI-3`
- **Owner Team:** [Team Atlas](../teams/team_atlas.md)
- **Status:** GA (General Availability since `2025-04-17`)
- **Annual Budget:** `$310K`
- **Primary KPI:** Global flag propagation p95 latency `310 ms`

## Governance Integration
Under the [Change Management & Canary Policy](../policies/pol_change_management.md) (`POL-CHG-03`), every Tier-1 service deployment must be gated by an Orion flag supporting instant rollback through the `1% -> 10% -> 50% -> 100%` canary stages. Flags stale for more than 90 days trigger automated Jira cleanup reminders.
