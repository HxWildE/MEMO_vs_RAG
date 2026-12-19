---
id: INC-2025-014
title: "INC-2025-014 — Edge DNS Flap in eu-central-2"
category: incidents
owner_team: TEAM-SOLSTICE
last_updated: 2025-03-02
status: resolved
related_docs: [TEAM-SOLSTICE, ARCH-GATEWAY, PROJ-BOREALIS, POL-INC-01]
---

# INC-2025-014 — Edge DNS Flap in `eu-central-2`

## Incident Metadata
- **Incident ID:** `INC-2025-014`
- **Date:** `2025-02-19`
- **Severity:** `SEV1` (governed by [POL-INC-01](../policies/pol_incident_severity.md))
- **Duration:** `47 minutes`
- **Customer Impact:** `18.4%` of edge HTTPS requests failed or timed out in `eu-central-2`
- **Primary Responder Team:** [Team Solstice](../teams/team_solstice.md)

## Root Cause
Stale Anycast DNS health-check TTL caching inside [Edge Gateway Proxy](../architecture/arch_gateway_proxy.md) kept routing traffic to two degraded ingress nodes during transient packet loss in Frankfurt.

## Resolution & Follow-Up
Engineers manually drained the affected BGP prefix within 47 minutes. The permanent fix was delivered by [Project Borealis](../projects/proj_borealis.md) (`BOR-2`), introducing signed quorum probes and an 18-second automated regional failover RTO.
