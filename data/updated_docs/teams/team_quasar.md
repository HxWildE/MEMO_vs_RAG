---
id: TEAM-QUASAR
title: "Team Quasar — AI Inference & Model Ops"
category: teams
owner_team: TEAM-QUASAR
last_updated: 2026-10-20
status: active
related_docs: [ARCH-MODELROUTER, PROJ-PRISM, INC-2026-019]
---

# Team Quasar — AI Inference & Model Ops

## Overview
Team Quasar manages internal ML inference infrastructure, model quantization workflows, GPU fleet utilization, and fallback routing logic powering semantic features across HeliosGrid Systems.

## Quick Facts
- **Team ID:** `TEAM-QUASAR`
- **Team Lead:** Kenji Takahashi (Staff ML Engineer)
- **Primary Office:** Singapore (relocated from Tokyo effective 2026-10-01)
- **Headcount:** 9 engineers
- **Slack Channel:** `#quasar-ml`
- **PagerDuty Escalation Key:** `PD-QUASAR`
- **Primary GPU Cluster:** `qgpu-apac-01`

## Ownership & Systems
- [Multi-Tier Inference Router](../architecture/arch_model_router.md) (`QRouter v1.9`), which balances traffic between `hg-mini-4b` and `hg-pro-32b`.
- Internal prompt-safety regression suite run prior to every model-weight promotion.

## Cross-Team Collaboration
- Serves semantic indexing inference requests for [Project Prism](../projects/proj_prism.md), owned by [Team Meridian](team_meridian.md).
- Investigated [INC-2026-019: Inference Router Fallback Loop](../incidents/inc_2026_019_router_timeout.md) and added strict request-header validation before fallback retries.
- Escalates reliability incidents using the SLAs in [POL-INC-01](../policies/pol_incident_severity.md).
