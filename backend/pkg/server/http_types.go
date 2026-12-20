package server

import "go-ws-server/pkg/server/types"

type MapInfo struct {
	Type        string `json:"type"`
	Name        string `json:"name"`
	CanvasSizeX int    `json:"canvas_size_x"`
	CanvasSizeY int    `json:"canvas_size_y"`
	// Theme is the art the client draws the map with: a key of ROOM_THEMES in frontend/public/RoomThemes.js
	Theme string `json:"theme"`
	// Layout is what the room shows, a row of cells per string: 'B' for a block, 'J' for a jump pad,
	// 'S' for spikes, 'C' for a cell of a crumbling platform and '.' for open space
	Layout []string `json:"layout"`
}

type GetMapsResponse struct {
	Maps []MapInfo `json:"maps"`
}

type CreateGameRequest struct {
	RoomName   string `json:"room_name"`
	PlayerName string `json:"player_name"`
	MapType    string `json:"map_type"`
}

type CreateGameResponse struct {
	RoomID      string `json:"room_id"`
	RoomCode    string `json:"room_code"`
	RoomName    string `json:"room_name"`
	PlayerID    string `json:"player_id"`
	PlayerToken string `json:"player_token"`
	CanvasSizeX int    `json:"canvas_size_x"`
	CanvasSizeY int    `json:"canvas_size_y"`
}

type JoinGameRequest struct {
	RoomCode   string `json:"room_code"`
	PlayerName string `json:"player_name"`
}

type JoinGameResponse struct {
	RoomID      string `json:"room_id"`
	RoomName    string `json:"room_name"`
	PlayerID    string `json:"player_id"`
	PlayerToken string `json:"player_token"`
	CanvasSizeX int    `json:"canvas_size_x"`
	CanvasSizeY int    `json:"canvas_size_y"`
}

// PlayerStatsDTO represents kill/death statistics for a player in API responses
type PlayerStatsDTO struct {
	PlayerID   string `json:"playerId"`
	PlayerName string `json:"playerName"`
	Kills      int    `json:"kills"`
	Deaths     int    `json:"deaths"`
}

// GetRoomStatsHTTPResponse represents the response to a room stats request
type GetRoomStatsHTTPResponse struct {
	Success     bool                       `json:"success"`
	RoomID      string                     `json:"roomId,omitempty"`
	PlayerStats map[string]*PlayerStatsDTO `json:"playerStats,omitempty"`
	Error       string                     `json:"error,omitempty"`
}

// TrainingSessionInfo represents a single training session available for spectating
type TrainingSessionInfo struct {
	RoomID         string  `json:"roomId"`
	RoomCode       string  `json:"roomCode"`
	TickMultiplier float64 `json:"tickMultiplier"`
	PlayerCount    int     `json:"playerCount"`
	SpectatorCount int     `json:"spectatorCount"`
	Duration       string  `json:"duration"` // How long session has been running (e.g., "5m32s")
}

// GetTrainingSessionsResponse represents the response to a training sessions request
type GetTrainingSessionsResponse struct {
	Sessions []TrainingSessionInfo `json:"sessions"`
}

// TrainingStepRequest is the body of POST /api/training/step. The training step API
// is training-only and unversioned: its shape may still change.
type TrainingStepRequest struct {
	// TicksPerStep is how many 20 ms ticks each non-reset room advances
	TicksPerStep int `json:"ticksPerStep"`
	// Rooms lists the rooms to step, each at most once
	Rooms []TrainingStepRoomRequest `json:"rooms"`
}

// TrainingStepRoomRequest is one room's entry in a training step request.
type TrainingStepRoomRequest struct {
	RoomID string `json:"roomId"`
	// PlayerToken must be that of the player who created the room, while it is in the room and
	// not a spectator (see GameRoom.isCreatorToken)
	PlayerToken string `json:"playerToken"`
	// Reset resets the room for a new episode instead of advancing it
	Reset bool `json:"reset,omitempty"`
	// Close removes the room instead of advancing it; it is allowed only on its own
	Close bool `json:"close,omitempty"`
	// Seed reseeds the room's random source on a reset; it is allowed only with Reset
	Seed *int64 `json:"seed,omitempty"`
	// Actions maps a player ID to the actions to apply for that player before the ticks
	Actions map[string][]types.BotAction `json:"actions,omitempty"`
}

// TrainingStepResponse is the response of POST /api/training/step. On success
// Rooms holds one entry per requested room, in request order.
type TrainingStepResponse struct {
	Success bool                     `json:"success"`
	Rooms   []TrainingStepRoomResult `json:"rooms,omitempty"`
	Error   string                   `json:"error,omitempty"`
}

// TrainingStepRoomResult is one room's entry in a training step response. A room
// that was stepped carries SimTimeMs, ObjectStates and PlayerStats, and RoomEffects,
// Lava and Cloaked while they apply; a room that was closed carries only RoomID; a room
// that failed validation carries ErrorCode and Error and was not changed.
type TrainingStepRoomResult struct {
	RoomID string `json:"roomId"`
	// SimTimeMs is the room's manual clock in milliseconds. It only increases; a
	// reset does not rewind it.
	SimTimeMs *int64 `json:"simTimeMs,omitempty"`
	// ObjectStates holds the true states of the players, arrows, items and crumbling
	// platforms, plus the blocks, jump pads and spikes on a reset step
	ObjectStates map[string]map[string]interface{} `json:"objectStates,omitempty"`
	// RoomEffects are the acting room effects, as on types.GameUpdate, each with the sim time
	// in ms at which it ends. Left out when none acts
	RoomEffects map[string]float64 `json:"roomEffects,omitempty"`
	// Lava is how the lava rises after the room's last reset, while it has sudden death. Left
	// out otherwise
	Lava *types.LavaInfo `json:"lava,omitempty"`
	// Cloaked is what the other players get in place of the state of each cloaked player, by
	// its ID, read with ObjectStates. Left out when nobody is cloaked
	Cloaked     map[string]map[string]interface{} `json:"cloaked,omitempty"`
	PlayerStats map[string]*PlayerStats           `json:"playerStats,omitempty"`
	// ErrorCode is one of not_found, forbidden or invalid
	ErrorCode string `json:"errorCode,omitempty"`
	Error     string `json:"error,omitempty"`
}

// HealthCheckResponse represents the response to a health check request
type HealthCheckResponse struct {
	Status    string `json:"status"`
	Timestamp string `json:"timestamp"`
}
