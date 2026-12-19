---
id: ARCH-GATEWAY
title: "Edge Gateway Proxy (HG-EdgeProxy v4.2)"
category: architecture
owner_team: TEAM-SOLSTICE
last_updated: 2026-05-22
status: production
related_docs: [TEAM-SOLSTICE, PROJ-BOREALIS, PROJ-KESTREL, PROJ-VEGA, INC-2025-014]
---

# Edge Gateway Proxy (`HG-EdgeProxy v4.2`)

## Overview
`HG-EdgeProxy v4.2` is a hardened Rust/Envoy fork terminating all inbound customer HTTPS traffic and outbound edge-agent tunnels across HeliosGrid's global points of presence.

## Technical Specifications
- **Owner Team:** [Team Solstice](../teams/team_solstice.md)
- **Public TLS Port:** `443` (TLS 1.3 only, HTTP/3 enabled)
- **Edge Agent mTLS Port:** `8443` (used exclusively by [Project Kestrel](../projects/proj_kestrel.md))
- **Primary Regional Hub:** `eu-central-2` (Frankfurt POP)
- **Rate-Limit Hook:** Inline gRPC callout to [Project Vega](../projects/proj_vega.md)
- **Failover Controller:** [Project Borealis](../projects/proj_borealis.md)

## Design Notes
Health check scores are published every 2 seconds to Borealis quorum coordinators. During [INC-2025-014](../incidents/inc_2025_014_dns_flap.md), cached DNS probe responses masked packet loss in `eu-central-2`; v4.2 disabled negative probe caching and added active TCP-reset detection.
