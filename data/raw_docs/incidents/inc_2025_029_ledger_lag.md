---
id: INC-2025-029
title: "INC-2025-029 — Audit Ledger Write Stall"
category: incidents
owner_team: TEAM-SENTINEL
last_updated: 2025-05-12
status: resolved
related_docs: [TEAM-SENTINEL, TEAM-MERIDIAN, PROJ-COBALT, ARCH-VAULT]
---

# INC-2025-029 — Audit Ledger Write Stall

## Incident Metadata
- **Incident ID:** `INC-2025-029`
- **Date:** `2025-05-03`
- **Severity:** `SEV2`
- **Duration:** `62 minutes`
- **Peak Lag:** `91,000 events` queued behind lock contention
- **Primary Responder Team:** [Team Sentinel](../teams/team_sentinel.md) (assisted by [Team Meridian](../teams/team_meridian.md))

## Root Cause
A routine key rollover inside [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) coincided with peak audit traffic, causing mutex lock contention on ledger shard `0x07` while old signatures were re-verified synchronously.

## Resolution & Follow-Up
Zero audit records were lost. Operators paused non-critical schema compaction and restarted stuck writers. Permanent remediation shipped in [Project Cobalt](../projects/proj_cobalt.md) (`COB-1`) via lock-free partitioned batch writers reaching `48,000 events/sec`.
