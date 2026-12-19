---
id: TEAM-SENTINEL
title: "Team Sentinel — Security & IAM"
category: teams
owner_team: TEAM-SENTINEL
last_updated: 2026-06-10
status: active
related_docs: [PROJ-COBALT, ARCH-VAULT, POL-SEC-04, POL-VND-06, INC-2025-053]
---

# Team Sentinel — Security & IAM

## Overview
Team Sentinel safeguards HeliosGrid Systems through cryptographic identity management, immutable audit logging, access governance, and third-party vendor security reviews.

## Quick Facts
- **Team ID:** `TEAM-SENTINEL`
- **Team Lead:** Viktor Halvorsen (Principal Engineer)
- **Primary Office:** Zurich
- **Headcount:** 11 engineers
- **Slack Channel:** `#sentinel-sec`
- **PagerDuty Escalation Key:** `PD-SENTINEL`
- **Hardware Root Facility:** `HSM-Alpha` (Zurich Vault Cage B)

## Ownership & Systems
- [Project Cobalt](../projects/proj_cobalt.md) (`COB-1`), the Unified Audit Ledger capturing tamper-evident system events.
- [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) (`VaultToken-v4`), issuing short-lived workload certificates.
- [Access Control & Key Rotation Policy](../policies/pol_access_control.md) (`POL-SEC-04`), enforcing dual approval for break-glass sessions.
- [Vendor Security Policy](../policies/pol_vendor_security.md) (`POL-VND-06`), requiring annual SOC 2 Type II attestations.

## Incident Involvement
- Led root-cause remediation for [INC-2025-053: Short-lived CA Rotation Failure](../incidents/inc_2025_053_vault_cert_expiry.md) after NTP clock skew blocked renewals.
- Co-investigated [INC-2025-029: Audit Ledger Write Stall](../incidents/inc_2025_029_ledger_lag.md) alongside [Team Meridian](team_meridian.md).

## Escalation Rule
Any break-glass production escalation requires dual approval from both the affected team lead and the on-call engineer holding `PD-SENTINEL`.
