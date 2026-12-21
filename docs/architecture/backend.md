# Backend Architecture - Go Game Server

This document is split into topic files in [`backend/`](backend/). Start at the [architecture
index](README.md), which says where to look for each task.

## Topic files

- [Backend overview and directory tree](backend/overview.md)
- [Server, rooms and events](backend/rooms.md)
- [Matches: rounds, phases and lava](backend/matches.md)
- [Match settings, mode switches, teams and the game master](backend/match-settings.md)
- [Game objects: the player](backend/game-objects.md)
- [Arrows](backend/arrows.md)
- [Items: kinds, explosions and player items](backend/items.md)
- [Items: arrow kinds and low gravity](backend/items-arrows.md)
- [Blocks, jump pads, spikes and crumbling platforms](backend/blocks-and-hazards.md)
- [HTTP API](backend/http-api.md)
- [Bot players and the Bot Action API](backend/bot-api.md)
- [WebSocket protocol](backend/websocket.md)
- [Concurrency model and several pods](backend/concurrency.md)
- [Training step API and training mode](backend/training-step.md)
- [Physics](backend/physics.md)
- [SIEM events and client limits](backend/siem-and-limits.md)
- [Maps](backend/maps.md)

## Where each section went

Each heading of the old single file, in its old order, with the topic file that holds it now.

- [Project Summary](backend/overview.md#project-summary)
- [Tech Stack](backend/overview.md#tech-stack)
- [Directory Structure](backend/overview.md#directory-structure)
- Core Components (its sections went to several files)
  - [Server](backend/rooms.md#server)
  - [GameRoom](backend/rooms.md#gameroom)
  - [Matches](backend/matches.md#matches), continued in [match-settings.md](backend/match-settings.md)
  - [Game master](backend/match-settings.md#game-master)
  - [Event System](backend/rooms.md#event-system)
  - [Object Management](backend/rooms.md#object-management)
- [Game Objects](backend/game-objects.md#game-objects)
  - [GameObject Interface](backend/game-objects.md#gameobject-interface)
  - [Player](backend/game-objects.md#player)
  - [Arrow](backend/arrows.md#arrow)
  - [Item](backend/items.md#item), continued in [items-arrows.md](backend/items-arrows.md)
  - [Block](backend/blocks-and-hazards.md#block)
  - [Jump pad and spikes](backend/blocks-and-hazards.md#jump-pad-and-spikes)
  - [Crumbling platform](backend/blocks-and-hazards.md#crumbling-platform)
- [HTTP API](backend/http-api.md#http-api), its bot players part in
  [bot-api.md](backend/bot-api.md#bot-players)
- [WebSocket Protocol](backend/websocket.md#websocket-protocol)
- [Several Pods](backend/concurrency.md#several-pods)
- [Bot Action API](backend/bot-api.md#bot-action-api)
- [Training Step API](backend/training-step.md#training-step-api)
- [Physics System](backend/physics.md#physics-system)
  - [Constants](backend/physics.md#constants)
  - [Collision Detection](backend/physics.md#collision-detection)
  - [Extrapolation](backend/physics.md#extrapolation)
- [Training Mode](backend/training-step.md#training-mode)
  - [Configuration](backend/training-step.md#configuration)
  - [Stepped Rooms](backend/training-step.md#stepped-rooms)
  - [Spectator Throttling](backend/training-step.md#spectator-throttling)
- [Concurrency Model](backend/concurrency.md#concurrency-model)
- [SIEM Events](backend/siem-and-limits.md#siem-events)
- [Client Limits](backend/siem-and-limits.md#client-limits)
- [Maps](backend/maps.md#maps)
- [Extension Points](backend/overview.md#extension-points)
