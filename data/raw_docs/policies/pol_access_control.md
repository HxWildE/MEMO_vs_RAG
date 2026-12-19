---
id: POL-SEC-04
title: "RBAC, Break-Glass & Key Rotation (POL-SEC-04)"
category: policies
owner_team: TEAM-SENTINEL
last_updated: 2026-05-08
status: active
related_docs: [TEAM-SENTINEL, ARCH-VAULT, PROJ-COBALT]
---

# RBAC, Break-Glass & Key Rotation (`POL-SEC-04`)

## Owner
[Team Sentinel](../teams/team_sentinel.md) (`TEAM-SENTINEL`)

## Core Requirements
- **MFA Standard:** Phishing-resistant `FIDO2` hardware security key required for all production access.
- **Static API Key Rotation:** Every `90 days` maximum (service-to-service workloads should migrate to [VaultToken-v4](../architecture/arch_identity_vault.md)).
- **Break-Glass Emergency Sessions:** Maximum duration of `60 minutes`, automatically revoked at expiry.
- **Dual Approval Requirement:** Break-glass activation requires explicit sign-off from both the owning team lead and the on-call engineer holding `PD-SENTINEL`.

## Auditability
Every privileged command and role elevation emits a signed immutable record to [Project Cobalt](../projects/proj_cobalt.md) within 5 seconds.
