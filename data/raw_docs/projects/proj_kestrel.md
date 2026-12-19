---
id: PROJ-KESTREL
title: "Project Kestrel — Lightweight Edge Agent"
category: projects
owner_team: TEAM-SOLSTICE
last_updated: 2026-05-02
status: GA
related_docs: [TEAM-SOLSTICE, ARCH-GATEWAY, ARCH-VAULT, INC-2025-053]
---

# Project Kestrel — Lightweight Edge Agent

## Summary
Project Kestrel is the single-binary Rust agent deployed on customer edge appliances to maintain mutual-TLS tunnels, report health metrics, and stream local configuration deltas.

## Key Facts
- **Project ID:** `PROJ-KESTREL`
- **Internal Codename:** `KES-1`
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Status:** GA (General Availability since `2026-01-22`)
- **Annual Budget:** `$610K`
- **Primary KPI:** Steady-state memory footprint `19 MB` RSS

## Connectivity & Identity
- Connects outbound to [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) on dedicated mTLS port `8443`.
- Renews short-lived client certificates automatically from [Identity Vault & Token Broker](../architecture/arch_identity_vault.md) (`VaultToken-v4`).

## Incident History
Certificate renewals silently stalled across 640 edge nodes during [INC-2025-053: Short-lived CA Rotation Failure](../incidents/inc_2025_053_vault_cert_expiry.md) due to signer clock skew. Kestrel v1.4 added dual-trust overlap verification and exponential jitter on renewals.
