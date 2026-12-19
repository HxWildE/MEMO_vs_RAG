---
id: PROJ-NIMBUS
title: "Project Nimbus — Cold-Tier Archive Migrator"
category: projects
owner_team: TEAM-MERIDIAN
last_updated: 2026-05-19
status: GA
related_docs: [TEAM-MERIDIAN, ARCH-STORAGE, POL-DAT-02, INC-2026-031]
---

# Project Nimbus — Cold-Tier Archive Migrator

## Summary
Project Nimbus automates tier transitions across HeliosGrid's NVMe hot stores, warm object buckets, and immutable cold-archive vaults while verifying end-to-end cryptographic integrity.

## Key Facts
- **Project ID:** `PROJ-NIMBUS`
- **Internal Codename:** `NIM-2`
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Status:** GA (General Availability since `2025-10-09`)
- **Annual Budget:** `$490K`
- **Primary KPI:** Monthly storage cost savings of `$64,000/month`

## Compliance & Verification
- Implements lifecycle transitions defined in [Storage Tiering Hierarchy](../architecture/arch_storage_tiering.md) using `BLAKE3-256` manifest digests.
- Enforces retention and hard-purge schedules required by [Data Retention Policy POL-DAT-02](../policies/pol_data_retention.md), including `7 years` cold retention for [Project Cobalt](proj_cobalt.md) audit logs.

## Remediation Link
After [INC-2026-031: Cold-Tier Manifest Checksum Drift](../incidents/inc_2026_031_archive_checksum.md), Nimbus added atomic two-phase manifest commits so partial multipart retries never publish unverified hashes.
