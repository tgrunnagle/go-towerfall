package server

import (
	"encoding/json"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
	"go-ws-server/pkg/util"
	"log"
)

// handleRejoinGame handles a player rejoining a game
func (s *Server) handleRejoinGame(conn *Connection, req types.RejoinGameRequest) {
	// Check if connection is already associated with a different player
	if conn.PlayerID != "" && conn.PlayerID != req.PlayerID {
		// cleanup
		oldRoom, exists := s.roomManager.GetGameRoom(conn.RoomID)
		if exists {
			log.Printf("handleRejoinGame: Removing player %s from room %s", conn.PlayerID, oldRoom.ID)
			oldRoom.RemovePlayer(conn.PlayerID)
			// The others see that it left, and who is the game master then
			s.queueFullUpdate(oldRoom.ID)
		}
	}

	// Check if connection is already associated with a different room
	if conn.RoomID != "" && conn.RoomID != req.RoomID {
		// cleanup
		oldRoom, exists := s.roomManager.GetGameRoom(conn.RoomID)
		if exists {
			log.Printf("handleRejoinGame: Removing connection %s from room %s", conn.ID, oldRoom.ID)
			s.removeConnectionForRoom(conn, oldRoom)
		}
	}

	room, exists := s.roomManager.GetGameRoom(req.RoomID)
	if !exists {
		log.Printf("handleRejoinGame: Room %s does not exist", req.RoomID)
		conn.WriteMutex.Lock()
		err := conn.writeLocked(types.Message{
			Type:    "RejoinGameResponse",
			Payload: util.Must(json.Marshal(types.RejoinGameResponse{Success: false, Error: "Room not found"})),
		})
		conn.WriteMutex.Unlock()
		if err != nil {
			log.Printf("handleRejoinGame: Error sending RejoinGameResponse to connection %s: %v", conn.ID, err)
		}
		return
	}

	player, exists := room.GetPlayer(req.PlayerID)
	if !exists {
		log.Printf("handleRejoinGame: Player %s not found in room %s", req.PlayerID, req.RoomID)
		s.reportDenied(conn.client, deniedRejoin, deniedPlayerNotFound, room)
		conn.WriteMutex.Lock()
		err := conn.writeLocked(types.Message{
			Type:    "RejoinGameResponse",
			Payload: util.Must(json.Marshal(types.RejoinGameResponse{Success: false, Error: "Player not found in room"})),
		})
		conn.WriteMutex.Unlock()
		if err != nil {
			log.Printf("handleRejoinGame: Error sending RejoinGameResponse to connection %s: %v", conn.ID, err)
		}
		return
	}

	if player.Token != req.PlayerToken {
		log.Printf("handleRejoinGame: Invalid player token for player %s in room %s", req.PlayerID, req.RoomID)
		reason := deniedInvalidToken
		if req.PlayerToken == "" {
			reason = deniedMissingToken
		}
		s.reportDenied(conn.client, deniedRejoin, reason, room)
		conn.WriteMutex.Lock()
		err := conn.writeLocked(types.Message{
			Type:    "RejoinGameResponse",
			Payload: util.Must(json.Marshal(types.RejoinGameResponse{Success: false, Error: "Invalid player token"})),
		})
		conn.WriteMutex.Unlock()
		if err != nil {
			log.Printf("handleRejoinGame: Error sending RejoinGameResponse to connection %s: %v", conn.ID, err)
		}
		return
	}

	// Update connection with new room and player
	s.serverLock.Lock()
	conn.RoomID = room.ID
	conn.PlayerID = player.ID
	conn.isBot = player.IsBot
	s.serverLock.Unlock()

	// Add connection to room
	s.addConnectionForRoom(conn, room)

	// The key-ups of keys pressed on an earlier connection may never arrive, so start
	// with no key held
	s.releaseHeldKeys(room, player.ID)

	// Send success response. The name is read first, as nothing waits for simLock while it holds
	// a connection's WriteMutex
	roomName := room.RoomName()
	conn.WriteMutex.Lock()
	err := conn.writeLocked(types.Message{
		Type: "RejoinGameResponse",
		Payload: util.Must(
			json.Marshal(
				types.RejoinGameResponse{
					Success:      true,
					RoomName:     roomName,
					RoomCode:     room.RoomCode,
					RoomPassword: room.Password,
					PlayerName:   player.Name,
					PlayerID:     player.ID,
					MapTheme:     room.currentMap().GetTheme(),
				},
			),
		),
	})
	conn.WriteMutex.Unlock()
	if err != nil {
		log.Printf("handleRejoinGame: Error sending RejoinGameResponse to connection %s: %v", conn.ID, err)
	}

	log.Printf("Player %s rejoined game room %s", conn.PlayerID, conn.RoomID)

	s.gameStateUpdateQueue <- GameUpdateQueueItem{
		RoomID: conn.RoomID,
		Update: &types.GameUpdate{FullUpdate: true},
	}

	s.spectatorUpdateQueue <- SpectatorUpdateQueueItem{
		RoomID: conn.RoomID,
	}
}

// handleKeyStatus handles key events (press/release)
func (s *Server) handleKeyStatus(conn *Connection, req types.KeyStatusRequest) {
	room, _, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)

	if !exists {
		log.Printf("handleKeyStatus: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}
	// A stepped room takes input only through the training step endpoint
	if room.IsStepped() {
		return
	}

	s.updateConnectionActivity(conn)

	// Create a PlayerInput event
	eventData := map[string]interface{}{
		"playerId": conn.PlayerID,
		"key":      req.Key,
		"isDown":   req.IsDown,
	}

	event := game_objects.NewGameEvent(
		conn.RoomID,
		game_objects.EventPlayerKeyInput,
		eventData,
		1,   // Priority TODO centralize priority settings
		nil, // No source object for user input
	)

	s.processEvent(room, event)
}

// releaseHeldKeys releases every key a player holds. A stepped room takes input only
// through the training step endpoint, so there it does nothing.
func (s *Server) releaseHeldKeys(room *GameRoom, playerID string) {
	if room.IsStepped() {
		return
	}
	s.processEvent(room, game_objects.NewGameEvent(
		room.ID,
		game_objects.EventPlayerKeysReleased,
		map[string]interface{}{"playerId": playerID},
		1,
		nil, // No source object for user input
	))
}

func (s *Server) handleClientState(conn *Connection, req types.ClientStateRequest) {
	room, _, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)

	if !exists {
		log.Printf("handleClientState: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}
	// A stepped room takes input only through the training step endpoint
	if room.IsStepped() {
		return
	}

	s.updateConnectionActivity(conn)

	// Create a PlayerInput event
	eventData := map[string]interface{}{
		"playerId":  conn.PlayerID,
		"direction": req.Direction,
	}

	event := game_objects.NewGameEvent(
		conn.RoomID,
		game_objects.EventPlayerDirection,
		eventData,
		1,   // Priority TODO centralize priority settings
		nil, // No source object for user input
	)

	s.processEvent(room, event)
}

func (s *Server) handlePlayerClick(conn *Connection, req types.PlayerClickRequest) {
	room, _, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)

	if !exists {
		log.Printf("handlePlayerClick: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}
	// A stepped room takes input only through the training step endpoint
	if room.IsStepped() {
		return
	}

	s.updateConnectionActivity(conn)

	// Create a PlayerInput event
	eventData := map[string]interface{}{
		"playerId": conn.PlayerID,
		"x":        req.X,
		"y":        req.Y,
		"isDown":   req.IsDown,
		"button":   req.Button,
	}

	event := game_objects.NewGameEvent(
		conn.RoomID,
		game_objects.EventPlayerClickInput,
		eventData,
		1,   // Priority TODO centralize priority settings
		nil, // No source object for user input
	)

	s.processEvent(room, event)
}

// handleItemVote sets the sender's vote on the kind of the next item. A vote that does not
// count is dropped without an answer, and one that does changes nothing that an update shows.
func (s *Server) handleItemVote(conn *Connection, req types.ItemVoteRequest) {
	room, _, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)
	if !exists {
		log.Printf("handleItemVote: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}
	s.updateConnectionActivity(conn)
	room.castItemVote(conn.PlayerID, req.Kind)
}

// handleSwitchTeam moves the sender to the other team, at once or at the next round, if it may
// (see switchTeam), and then sends the room a full update. It carries a new team in the player's
// state and in the scores, and a team queued for the next round only in the scores. A switch that
// is refused is dropped without an answer.
func (s *Server) handleSwitchTeam(conn *Connection) {
	room, _, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)
	if !exists {
		log.Printf("handleSwitchTeam: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}
	s.updateConnectionActivity(conn)
	if room.switchTeam(conn.PlayerID) {
		s.queueFullUpdate(room.ID)
	}
}

// handleSetSpectator makes the sender a spectator or a player, if it may switch (see
// setSpectator), and then sends the room a full update and the list of its spectators. A message
// that changes nothing is dropped without an answer, as is one that does not name the role.
func (s *Server) handleSetSpectator(conn *Connection, req types.SetSpectatorRequest) {
	room, _, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)
	if !exists {
		log.Printf("handleSetSpectator: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}
	s.updateConnectionActivity(conn)
	if req.IsSpectator != nil && room.setSpectator(conn.PlayerID, *req.IsSpectator) {
		s.queueFullUpdate(room.ID)
		s.spectatorUpdateQueue <- SpectatorUpdateQueueItem{RoomID: room.ID}
	}
}

// processEvent applies an event to a room and queues the resulting update for the
// room's WebSocket connections.
func (s *Server) processEvent(room *GameRoom, event *game_objects.GameEvent) {
	if update := eventUpdate(room, event); update != nil {
		s.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: room.ID, Update: update}
	}
}

// eventUpdate applies an event to a room and returns the update to send for it, or nil
// when nothing changed. When a match has entered a new phase, or the event changed what
// only a full update carries, the update is a full one, also if nothing else changed. The
// room's simulation lock is held throughout, so the states are the ones the event left behind.
func eventUpdate(room *GameRoom, event *game_objects.GameEvent) *types.GameUpdate {
	room.simLock.Lock()
	defer room.simLock.Unlock()

	roomHandleResult := applyEventLocked(room, event)
	var updates *types.GameUpdate
	switch {
	case room.matchPhaseUnsent() || room.fullUpdateOwed:
		updates = fullUpdateLocked(room)
	case len(roomHandleResult.UpdatedObjects) == 0 && len(roomHandleResult.Events) == 0:
		return nil
	default:
		updates = &types.GameUpdate{
			Seq:          room.nextUpdateSeq(),
			SimTimeMs:    room.SimTimeMs(),
			FullUpdate:   false,
			ObjectStates: make(map[string]map[string]interface{}),
			TrainingInfo: room.trainingInfo(),
			Match:        room.matchInfo(),
			RoomEffects:  room.effects.Active(room.clock.Now()),
			Cloaked:      room.cloakedStates(),
		}
		for objectID, obj := range roomHandleResult.UpdatedObjects {
			if obj == nil {
				updates.ObjectStates[objectID] = nil
			} else {
				updates.ObjectStates[objectID] = obj.GetState()
			}
		}
	}
	updates.Events = make([]types.GameUpdateEvent, 0, len(roomHandleResult.Events))
	for _, event := range roomHandleResult.Events {
		updates.Events = append(updates.Events, types.GameUpdateEvent{
			Type:            event.EventType,
			Data:            event.Data,
			PlayerPositions: event.PlayerPositions(),
		})
	}

	// Include training completion status in updates for training mode games
	if room.IsTrainingMode() {
		updates.TrainingComplete = room.IsTrainingComplete()
	}

	return updates
}

// fullUpdate returns an update with the state of every object in a room. It counts as the
// update that carries the phase of the room's match, so the caller must send it to the room.
func fullUpdate(room *GameRoom) *types.GameUpdate {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	return fullUpdateLocked(room)
}

// fullUpdateLocked is fullUpdate for a caller that holds the room's simulation lock. That
// caller, too, must send the update to the room.
func fullUpdateLocked(room *GameRoom) *types.GameUpdate {
	if room.match != nil {
		room.match.unsent = false
	}
	room.fullUpdateOwed = false
	// A training room, stepped or not, sends no settings: a stepped room keeps its own only for
	// the checks of its features and item drops, and nobody can change them
	var settings, pending *types.RoomSettings
	if !room.IsTrainingMode() {
		settings = cloneSettings(room.settings)
		settings.RoomName = room.name
		if room.pendingSettings != nil {
			pending = cloneSettings(room.pendingSettings)
			pending.RoomName = room.name
		}
	}
	gameMasterID, gameMasterName := room.gameMaster()
	return &types.GameUpdate{
		Seq:             room.nextUpdateSeq(),
		SimTimeMs:       room.SimTimeMs(),
		FullUpdate:      true,
		ObjectStates:    room.ObjectManager.GetAllStates(),
		TrainingInfo:    room.trainingInfo(),
		Match:           room.matchInfo(),
		MapTheme:        room.currentMap().GetTheme(),
		RoomEffects:     room.effects.Active(room.clock.Now()),
		Cloaked:         room.cloakedStates(),
		GameMasterID:    gameMasterID,
		GameMasterName:  gameMasterName,
		Settings:        settings,
		PendingSettings: pending,
	}
}

// applyEvent runs an event through the room and records the kills and deaths it
// caused, with the room's simulation lock held.
func applyEvent(room *GameRoom, event *game_objects.GameEvent) *HandleEventResult {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	return applyEventLocked(room, event)
}

// applyEventLocked is applyEvent for a caller that holds the room's simulation lock.
// Every path that advances a room's simulation goes through it.
func applyEventLocked(room *GameRoom, event *game_objects.GameEvent) *HandleEventResult {
	result := room.Handle([]*game_objects.GameEvent{event})
	for _, raised := range result.Events {
		if raised.EventType != game_objects.EventPlayerDied {
			continue
		}
		// Record death for the player who died
		victimID, _ := raised.Data["objectID"].(string)
		if victimID != "" {
			room.RecordDeath(victimID)
		}

		// Record kill for the player who killed (if any). One that died in the blast of its
		// own bomb arrow or mine gets no kill for that
		killerID, _ := raised.Data["killerID"].(string)
		if killerID == victimID {
			killerID = ""
			if victimID != "" {
				room.RecordSelfKill(victimID)
			}
		}
		if killerID != "" {
			room.RecordKill(killerID)
		}
		if victimID != "" {
			room.siem.playerDied(room, victimID, killerID)
		}

		// Track kills for training mode completion
		if room.IsTrainingMode() {
			room.IncrementKillCount()
		}
	}
	if event.EventType == game_objects.EventGameTick {
		room.advanceMatch()
	}
	return result
}

// handleExitGame handles a player exiting a game
func (s *Server) handleExitGame(conn *Connection, _ types.ExitGameRequest) {
	room, player, exists := s.findRoomAndPlayer(conn, conn.RoomID, conn.PlayerID)

	if !exists {
		log.Printf("handleExitGame: Failed for find room %s or player %s", conn.RoomID, conn.PlayerID)
		return
	}

	// Remove player from room
	room.RemovePlayer(player.ID)

	// Remove connection from room
	s.removeConnectionForRoom(conn, room)

	s.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: room.ID, Update: &types.GameUpdate{FullUpdate: true}}

	conn.WriteMutex.Lock()
	conn.RoomID = ""
	if err := conn.writeLocked(types.Message{
		Type:    "ExitGameResponse",
		Payload: util.Must(json.Marshal(types.ExitGameResponse{Success: true})),
	}); err != nil {
		log.Printf("Failed to send ExitGameResponse to connection %s: %v", conn.ID, err)
	}
	conn.WriteMutex.Unlock()

	log.Printf("Player %s exited game room %s", player.ID, room.ID)

	s.spectatorUpdateQueue <- SpectatorUpdateQueueItem{RoomID: room.ID}
}

func (s *Server) addConnectionForRoom(conn *Connection, room *GameRoom) {
	s.serverLock.Lock()
	if _, exists := s.connectionsByRoom[room.ID]; !exists {
		s.connectionsByRoom[room.ID] = make(map[string]*Connection)
	}
	s.connectionsByRoom[room.ID][conn.ID] = conn
	s.recordActivityLocked(room.ID, conn.isBot)
	gameMasterChanged := s.syncConnectedPlayersLocked(room.ID)
	s.serverLock.Unlock()
	if gameMasterChanged {
		s.queueFullUpdate(room.ID)
	}
}

func (s *Server) removeConnectionForRoom(conn *Connection, room *GameRoom) {
	s.serverLock.Lock()
	if _, exists := s.connectionsByRoom[room.ID]; exists {
		delete(s.connectionsByRoom[room.ID], conn.ID)
		if len(s.connectionsByRoom[room.ID]) == 0 {
			delete(s.connectionsByRoom, room.ID)
		}
	}
	s.recordActivityLocked(room.ID, conn.isBot)
	gameMasterChanged := s.syncConnectedPlayersLocked(room.ID)
	s.serverLock.Unlock()
	if gameMasterChanged {
		s.queueFullUpdate(room.ID)
	}
}

func (s *Server) updateConnectionActivity(conn *Connection) {
	s.serverLock.Lock()
	s.recordActivityLocked(conn.RoomID, conn.isBot)
	s.serverLock.Unlock()
}

func (s *Server) sendErrorMessage(conn *Connection, message string) {
	conn.WriteMutex.Lock()
	if err := conn.writeLocked(types.Message{
		Type:    "ErrorMessage",
		Payload: util.Must(json.Marshal(types.ErrorMessage{Message: message})),
	}); err != nil {
		log.Printf("Failed to send ErrorMessage to connection %s: %v", conn.ID, err)
	}
	conn.WriteMutex.Unlock()
}

func (s *Server) findRoomAndPlayer(conn *Connection, roomID string, playerID string) (*GameRoom, *ConnectedPlayer, bool) {
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		s.sendErrorMessage(conn, "Room not found")
		return nil, nil, false
	}
	player, exists := room.GetPlayer(playerID)
	if !exists {
		s.sendErrorMessage(conn, "Player not found")
		return nil, nil, false
	}
	return room, player, true
}
