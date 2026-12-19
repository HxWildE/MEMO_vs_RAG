---
id: ARCH-STORAGE
title: "Storage Tiering Hierarchy"
category: architecture
owner_team: TEAM-MERIDIAN
last_updated: 2026-05-25
status: production
related_docs: [TEAM-MERIDIAN, PROJ-NIMBUS, POL-DAT-02, INC-2026-031]
---

# Storage Tiering Hierarchy

## Overview
HeliosGrid stores logs, metrics, backups, and compliance records across three cost-optimized storage tiers managed automatically by [Project Nimbus](../projects/proj_nimbus.md).

## Tier Specifications
| Tier | Backing Media | Window | Integrity Check |
| :--- | :--- | :--- | :--- |
| **Hot** | Local `NVMe` | `30 days` | CRC32C inline |
| **Warm** | Object `S3-IA` | `180 days` | `BLAKE3-256` manifest |
| **Cold** | `Glacier-Deep` | `7 years` (audit logs) | `BLAKE3-256` dual-verified |

- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Checksum Algorithm:** `BLAKE3-256`
- **Policy Reference:** [Data Retention Policy POL-DAT-02](../policies/pol_data_retention.md)

## Known Safeguard
Following [INC-2026-031: Cold-Tier Manifest Checksum Drift](../incidents/inc_2026_031_archive_checksum.md), objects cannot transition to Glacier-Deep until a two-phase manifest commit matches source and destination `BLAKE3-256` digests.
