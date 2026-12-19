---
id: POL-CHG-03
title: "Change Management & Canary Policy (POL-CHG-03)"
category: policies
owner_team: TEAM-AURORA
last_updated: 2026-04-15
status: active
related_docs: [TEAM-AURORA, PROJ-ORION, TEAM-ATLAS, TEAM-SOLSTICE]
---

# Change Management & Canary Policy (`POL-CHG-03`)

## Owner
[Team Aurora](../teams/team_aurora.md) (`TEAM-AURORA`)

## Canary Rollout Stages
All Tier-1 production services must roll out progressively through four mandatory stages:
`1% -> 10% -> 50% -> 100%`
- Minimum bake time per stage: `20 minutes`
- Automatic rollback triggers if error rate increases by >0.5% above baseline.

## Feature Flag Mandate
Every Tier-1 behavior change must ship behind a kill-switch managed by [Project Orion](../projects/proj_orion.md) (`ORI-3`), maintained by [Team Atlas](../teams/team_atlas.md).

## Holiday Freeze Window
A mandatory production change freeze is enforced annually from **December 18 through January 4** (`Dec 18 – Jan 4`). Only SEV1/SEV2 emergency fixes approved by the VP of Engineering may deploy during the freeze.
