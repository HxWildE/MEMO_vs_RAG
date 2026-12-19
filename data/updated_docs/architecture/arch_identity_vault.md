---
id: ARCH-VAULT
title: "Identity Vault & Token Broker (VaultToken-v4)"
category: architecture
owner_team: TEAM-SENTINEL
last_updated: 2026-11-01
status: production
related_docs: [TEAM-SENTINEL, PROJ-COBALT, PROJ-KESTREL, POL-SEC-04, INC-2025-053]
---

# Identity Vault & Token Broker (`VaultToken-v4`)

## Overview
`VaultToken-v4` is HeliosGrid's internal certificate authority and short-lived token broker. Services authenticate via workload identity attestations rather than static long-lived secrets.

## Technical Specifications
- **Owner Team:** [Team Sentinel](../teams/team_sentinel.md)
- **Short-Lived Leaf Certificate TTL:** `6 hours` (tightened from 12 hours in November 2026)
- **Intermediate CA Rotation Window:** every `90 days`
- **Hardware Root Module:** `HSM-Alpha` (Zurich Vault Cage B)
- **Clock-Skew Tolerance:** `30 seconds` (tightened after [INC-2025-053](../incidents/inc_2025_053_vault_cert_expiry.md))

## Key Consumers
- [Project Cobalt](../projects/proj_cobalt.md) signs audit ledger batches using VaultToken-v4 keys.
- [Project Kestrel](../projects/proj_kestrel.md) renews mutual-TLS client certificates against port `8443` flows.
- Governed by [Access Control & Key Rotation Policy](../policies/pol_access_control.md) (`POL-SEC-04`).
