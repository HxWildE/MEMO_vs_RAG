---
id: PROJ-BOREALIS
title: "Project Borealis — Regional Failover Mesh"
category: projects
owner_team: TEAM-SOLSTICE
last_updated: 2026-04-11
status: GA
related_docs: [TEAM-SOLSTICE, ARCH-GATEWAY, INC-2025-014]
---

# Project Borealis — Regional Failover Mesh

## Summary
Project Borealis provides automated regional traffic draining and BGP Anycast failover across all HeliosGrid edge points of presence.

## Key Facts
- **Project ID:** `PROJ-BOREALIS`
- **Internal Codename:** `BOR-2`
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Status:** GA (General Availability since `2025-09-04`)
- **Annual Budget:** `$980K`
- **Primary KPI:** Regional failover Recovery Time Objective (RTO) of `18 seconds`

## How It Works
Health probes running inside [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) publish signed quorum scores every 2 seconds. If fewer than 75% of probes confirm regional health across two consecutive windows, Borealis withdraws the affected Anycast prefix and routes customers to the nearest healthy POP.

## Remediation Link
Borealis was fast-tracked after [INC-2025-014: Edge DNS Flap in eu-central-2](../incidents/inc_2025_014_dns_flap.md) exposed stale health-check TTL caching during partial packet loss.
