---
id: TEAM-AURORA
title: "Team Aurora — Customer Reliability & SRE"
category: teams
owner_team: TEAM-AURORA
last_updated: 2026-06-20
status: active
related_docs: [ARCH-OBSERVABILITY, POL-INC-01, POL-CHG-03, POL-ONC-05, POL-PMR-07]
---

# Team Aurora — Customer Reliability & SRE

## Overview
Team Aurora anchors site reliability engineering at HeliosGrid Systems. The team runs the observability platform, coordinates SEV1/SEV2 incident response, stewards blameless postmortems, and owns release-safety policies.

## Quick Facts
- **Team ID:** `TEAM-AURORA`
- **Team Lead:** Hannah Lindstrom (Director of SRE)
- **Primary Office:** Toronto
- **Headcount:** 12 engineers
- **Slack Channel:** `#aurora-sre`
- **PagerDuty Escalation Key:** `PD-AURORA`
- **Postmortem Review Slot:** Thursdays at 15:00 UTC

## Ownership & Systems
- [Observability Stack](../architecture/arch_observability_stack.md) (`BeaconOps`) and paging gateway `PD-Bridge v2`.
- [Incident Severity & Escalation Policy](../policies/pol_incident_severity.md) (`POL-INC-01`).
- [Change Management & Canary Policy](../policies/pol_change_management.md) (`POL-CHG-03`).
- [On-Call Compensation Policy](../policies/pol_oncall_compensation.md) (`POL-ONC-05`).
- [Blameless Postmortem Standards](../policies/pol_postmortem_standards.md) (`POL-PMR-07`).

## Cross-Team Role
Team Aurora does not own customer-facing product features; instead, it pairs with [Team Atlas](team_atlas.md), [Team Sentinel](team_sentinel.md), [Team Meridian](team_meridian.md), [Team Solstice](team_solstice.md), and [Team Quasar](team_quasar.md) to drive error-budget accountability and enforce P0/P1 action-item SLAs after major outages.
