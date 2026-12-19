---
id: INC-2025-053
title: "INC-2025-053 — Short-Lived CA Rotation Failure"
category: incidents
owner_team: TEAM-SENTINEL
last_updated: 2025-10-05
status: resolved
related_docs: [TEAM-SENTINEL, ARCH-VAULT, PROJ-KESTREL, POL-INC-01]
---

# INC-2025-053 — Short-Lived CA Rotation Failure

## Incident Metadata
- **Incident ID:** `INC-2025-053`
- **Date:** `2025-09-28`
- **Severity:** `SEV1`
- **Duration:** `51 minutes`
- **Affected Fleet:** `640` customer edge nodes running [Project Kestrel](../projects/proj_kestrel.md)
- **Primary Responder Team:** [Team Sentinel](../teams/team_sentinel.md)

## Root Cause
A misconfigured NTP pool caused `118 seconds` of forward clock skew on the secondary signer node inside [Identity Vault & Token Broker](../architecture/arch_identity_vault.md). Newly minted certificates appeared "not yet valid" to Kestrel agents, blocking mutual-TLS renewals on port `8443`.

## Resolution & Follow-Up
Sentinel forced immediate NTP resync, issued overlapped leaf certs valid for `12 hours`, and tightened VaultToken-v4's automated clock-skew abort alarm to `30 seconds`.
