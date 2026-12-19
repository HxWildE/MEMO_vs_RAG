---
id: PROJ-COBALT
title: "Project Cobalt — Unified Audit Ledger"
category: projects
owner_team: TEAM-SENTINEL
last_updated: 2026-03-19
status: GA
related_docs: [TEAM-SENTINEL, ARCH-VAULT, INC-2025-029, POL-DAT-02]
---

# Project Cobalt — Unified Audit Ledger

## Summary
Project Cobalt is HeliosGrid's cryptographically signed, append-only audit ledger recording authentication events, IAM policy changes, and break-glass session approvals.

## Key Facts
- **Project ID:** `PROJ-COBALT`
- **Internal Codename:** `COB-1`
- **Owner Team:** [Team Sentinel](../teams/team_sentinel.md)
- **Status:** GA (General Availability since `2025-08-12`)
- **Annual Budget:** `$820K`
- **Primary KPI:** Immutable write throughput of `48,000 events/sec`

## Dependencies & Retention
- Every ledger batch is signed by workload keys obtained from [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) (`VaultToken-v4`).
- Under [Data Retention Policy POL-DAT-02](../policies/pol_data_retention.md), Cobalt audit logs are archived into cold storage for `7 years` via [Project Nimbus](proj_nimbus.md).

## Remediation Link
Cobalt's partitioned write pipeline eliminated shard `0x07` lock contention first seen during [INC-2025-029: Audit Ledger Write Stall](../incidents/inc_2025_029_ledger_lag.md).
