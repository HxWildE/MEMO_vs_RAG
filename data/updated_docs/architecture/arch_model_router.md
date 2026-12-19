---
id: ARCH-MODELROUTER
title: "Multi-Tier Inference Router (QRouter v1.9)"
category: architecture
owner_team: TEAM-QUASAR
last_updated: 2026-11-10
status: production
related_docs: [TEAM-QUASAR, PROJ-PRISM, INC-2026-019]
---

# Multi-Tier Inference Router (`QRouter v1.9`)

## Overview
`QRouter v1.9` routes internal AI inference workloads across cost-efficient on-premises GPUs and higher-capacity fallback models while enforcing strict latency budgets and circuit breakers.

## Technical Specifications
- **Owner Team:** [Team Quasar](../teams/team_quasar.md)
- **Primary Model Tier:** `hg-mini-4b` (on-prem GPU cluster `qgpu-apac-01`)
- **Fallback Model Tier:** `hg-pro-32b`
- **Per-Request Timeout:** `1,800 ms` (lowered from 2,500 ms)
- **Circuit Breaker Threshold:** `25%` error rate measured over a `30 seconds` sliding window
- **Primary Internal Caller:** [Project Prism](../projects/proj_prism.md)

## Safety Hardening
After [INC-2026-019: Inference Router Fallback Loop](../incidents/inc_2026_019_router_timeout.md), QRouter enforces `max_fallback_hops = 1` and rejects malformed batch headers with HTTP `400` instead of retrying the fallback tier.
