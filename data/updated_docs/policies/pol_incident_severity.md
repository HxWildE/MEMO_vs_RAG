---
id: POL-INC-01
title: "Incident Severity & Escalation SLAs (POL-INC-01)"
category: policies
owner_team: TEAM-AURORA
last_updated: 2026-11-12
status: active
related_docs: [TEAM-AURORA, ARCH-OBSERVABILITY, POL-PMR-07]
---

# Incident Severity & Escalation SLAs (`POL-INC-01`)

## Owner
[Team Aurora](../teams/team_aurora.md) (`TEAM-AURORA`)

## Severity Matrix
| Severity | Ack SLA | Status Update Cadence | Trigger Criteria |
| :--- | :--- | :--- | :--- |
| **SEV1** | `3 minutes` | Every `15 minutes` | Production outage or >10% request failure |
| **SEV2** | `15 minutes` | Every `30 minutes` | Significant degradation or workaround required |
| **SEV3** | `4 hours` | Twice daily | Minor feature impact, non-critical lag |
| **SEV4** | `2 business days` | Weekly | Cosmetic or internal backlog issue |

## Executive Sponsor
All **SEV1** incidents automatically notify the SEV1 Executive Sponsor: **Marcus Bennett** (VP of Engineering, replacing Elena Kowalski effective 2026-11-01).

## Post-Incident Requirements
Every SEV1 and SEV2 incident must produce a blameless postmortem following [POL-PMR-07](pol_postmortem_standards.md). Paging delivery is routed through `PD-Bridge v2` inside [BeaconOps](../architecture/arch_observability_stack.md).
