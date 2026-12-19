---
id: POL-DAT-02
title: "Data Retention & Purge Rules (POL-DAT-02)"
category: policies
owner_team: TEAM-MERIDIAN
last_updated: 2026-11-03
status: active
related_docs: [TEAM-MERIDIAN, ARCH-STORAGE, PROJ-NIMBUS, PROJ-COBALT]
---

# Data Retention & Purge Rules (`POL-DAT-02`)

## Owner
[Team Meridian](../teams/team_meridian.md) (`TEAM-MERIDIAN`)

## Retention Schedule
- **Customer Telemetry (Hot NVMe):** `30 days`
- **Customer Telemetry (Warm S3-IA):** `180 days`
- **Security Audit Logs ([Project Cobalt](../projects/proj_cobalt.md), Cold Glacier-Deep):** `7 years`
- **PII Hard-Purge SLA (after verified deletion request):** `7 days` (halved from 14 days for stricter compliance)
- **Encrypted Backup Purge Grace Period:** `30 days`

## Enforcement
Lifecycle transitions and cryptographic verification are executed automatically by [Project Nimbus](../projects/proj_nimbus.md) following the [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md). Any retention exception requires written sign-off from both [Team Meridian](../teams/team_meridian.md) and [Team Sentinel](../teams/team_sentinel.md).
