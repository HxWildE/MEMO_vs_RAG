---
id: INC-2026-019
title: "INC-2026-019 — Inference Router Fallback Loop"
category: incidents
owner_team: TEAM-QUASAR
last_updated: 2026-03-18
status: resolved
related_docs: [TEAM-QUASAR, ARCH-MODELROUTER, PROJ-PRISM]
---

# INC-2026-019 — Inference Router Fallback Loop

## Incident Metadata
- **Incident ID:** `INC-2026-019`
- **Date:** `2026-03-11`
- **Severity:** `SEV3`
- **Duration:** `74 minutes`
- **Customer Impact:** Delayed log anomaly summaries inside BeaconOps (zero traffic loss)
- **Primary Responder Team:** [Team Quasar](../teams/team_quasar.md)

## Root Cause
An unvalidated batch header sent by [Project Prism](../projects/proj_prism.md) v0.8 failed validation on `hg-mini-4b`. [QRouter v1.9](../architecture/arch_model_router.md) treated the failure as a transient capacity error and retried `hg-pro-32b` recursively, multiplying queue depth until requests hit the `2,500 ms` timeout.

## Resolution & Follow-Up
Team Quasar introduced `max_fallback_hops = 1` and mapped malformed-input errors strictly to HTTP `400` with zero retries.
