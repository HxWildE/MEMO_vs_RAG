---
id: ARCH-OBSERVABILITY
title: "Observability Stack (BeaconOps)"
category: architecture
owner_team: TEAM-AURORA
last_updated: 2026-06-16
status: production
related_docs: [TEAM-AURORA, ARCH-EVENTBUS, PROJ-PRISM, POL-INC-01]
---

# Observability Stack (`BeaconOps`)

## Overview
`BeaconOps` centralizes metrics, distributed traces, anomaly summaries, and automated PagerDuty alerts for every production service at HeliosGrid Systems.

## Technical Specifications
- **Owner Team:** [Team Aurora](../teams/team_aurora.md)
- **Metrics Retention Window:** `400 days`
- **Trace Sampling Rate:** `10%` baseline (`100%` on HTTP 5xx / error spans)
- **Alert Paging Bridge:** `PD-Bridge v2`
- **Upstream Event Feed:** [Telemetry Event Bus](../architecture/arch_event_bus.md) (`PulseMesh v2.7`)
- **Log Anomaly Feed:** [Project Prism](../projects/proj_prism.md)

## Alert Routing
Alerts map directly to SEV1–SEV4 response targets specified in the [Incident Severity Policy](../policies/pol_incident_severity.md) (`POL-INC-01`), dispatching to each team's escalation key (`PD-ATLAS`, `PD-SENTINEL`, `PD-MERIDIAN`, `PD-SOLSTICE`, `PD-AURORA`, or `PD-QUASAR`).
