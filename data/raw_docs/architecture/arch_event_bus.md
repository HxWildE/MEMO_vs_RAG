---
id: ARCH-EVENTBUS
title: "Telemetry Event Bus (PulseMesh v2.7)"
category: architecture
owner_team: TEAM-MERIDIAN
last_updated: 2026-06-01
status: production
related_docs: [TEAM-MERIDIAN, PROJ-PRISM, PROJ-LUMEN, ARCH-OBSERVABILITY, INC-2025-067]
---

# Telemetry Event Bus (`PulseMesh v2.7`)

## Overview
`PulseMesh v2.7` is the high-throughput distributed message broker decoupling telemetry producers from downstream billing, indexing, and alerting consumers.

## Technical Specifications
- **Owner Team:** [Team Meridian](../teams/team_meridian.md)
- **Topic Partitions (default):** `128`
- **Replication Factor:** `3` across distinct availability zones
- **Replay Retention Buffer:** `72 hours`
- **Maximum Single Payload:** `256 KB`
- **Consumer Session Timeout:** `15 seconds`

## Primary Consumers
- [Project Lumen](../projects/proj_lumen.md) ingests usage metering topics for hourly billing.
- [Project Prism](../projects/proj_prism.md) consumes structured application log topics.
- [Observability Stack](../architecture/arch_observability_stack.md) (`BeaconOps`) subscribes to real-time metric streams.

## Operational Lesson
In [INC-2025-067](../incidents/inc_2025_067_event_bus_backlog.md), worker garbage-collection pauses exceeded the `15 seconds` consumer session timeout, triggering a rebalance storm of 4.2M queued messages.
