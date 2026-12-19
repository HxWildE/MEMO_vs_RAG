---
id: INC-2026-031
title: "INC-2026-031 — Cold-Tier Manifest Checksum Drift"
category: incidents
owner_team: TEAM-MERIDIAN
last_updated: 2026-05-14
status: resolved
related_docs: [TEAM-MERIDIAN, PROJ-NIMBUS, ARCH-STORAGE, POL-DAT-02]
---

# INC-2026-031 — Cold-Tier Manifest Checksum Drift

## Incident Metadata
- **Incident ID:** `INC-2026-031`
- **Date:** `2026-05-04`
- **Severity:** `SEV2`
- **Duration:** `115 minutes`
- **Scope:** `3,410 objects` quarantined (zero data loss)
- **Primary Responder Team:** [Team Meridian](../teams/team_meridian.md)

## Root Cause
A partial multipart upload retry inside [Project Nimbus](../projects/proj_nimbus.md) appended a stale chunk digest to the manifest before clearing the failed part hash, causing `BLAKE3-256` verification failures against [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md) rules.

## Resolution & Follow-Up
All `3,410` objects were rebuilt cleanly from warm `S3-IA` copies still within the `180 days` window defined by [POL-DAT-02](../policies/pol_data_retention.md). Nimbus now requires atomic two-phase manifest commits.
