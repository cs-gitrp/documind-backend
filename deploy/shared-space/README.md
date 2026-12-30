---
title: Shared backends
emoji: 📚
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
short_description: Distill's backend, with room for other light ones
pinned: false
---

# Shared backends: one server

Backends that are light on the CPU share this machine (2 CPUs, 16 GB):

| Address | Program | Code |
| --- | --- | --- |
| `/v1/*` | [Distill](https://github.com/cs-gitrp/distill), a gateway that makes AI agents cheaper | `cs-gitrp/distill` |
| everything else | [DocuMind](https://documind-ai-ashy-ten.vercel.app): built in, switched off (`SPACE_OFF=documind`). Its backend runs on its own Space, which has more CPUs ([ADR 0002](https://github.com/cs-gitrp/documind-backend/blob/main/docs/adr/0002-backend-stays-on-its-zerogpu-space.md)) | `cs-gitrp/documind-backend` |
| `/_space/status` | How both are doing: memory, restarts, versions | here |

`run.py` starts each program that isn't switched off as its own program, with its own packages, its own keys and its own memory limit. If one stops, hangs or
grows too large it is started again and the other carries on. Caddy (`Caddyfile`) passes requests on and logs none of them.

Edit these files in `documind-backend/deploy/shared-space`, not here. **This Space must never be paused, deleted, renamed, duplicated or
given other hardware:** free Docker Spaces can no longer be created, and a paused one may not start again.
