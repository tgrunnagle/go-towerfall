package types

import (
	"encoding/json"
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"maps"
	"slices"
)

// Message represents a WebSocket message
type Message struct {
	Type    string          `json:"type"`
	Payload json.RawMessage `json:"payload"`
}

// Request/Response structs
type CreateGameRequest struct {
	RoomName   string `json:"roomName"`
	PlayerName string `json:"playerName"`
}

type CreateGameResponse struct {
	Success      bool   `json:"success"`
	Error        string `json:"error"`
	RoomID       string `json:"roomId"`
	RoomName     string `json:"roomName"`
	RoomCode     string `json:"roomCode"`
	RoomPassword string `json:"roomPassword"`
	PlayerID     string `json:"playerId"`
	PlayerToken  string `json:"playerToken"`
}

type JoinGameRequest struct {
	RoomCode     string `json:"roomCode"`
	RoomPassword string `json:"roomPassword"`
	PlayerName   string `json:"playerName"`
}

type JoinGameResponse struct {
	Success     bool   `json:"success"`
	Error       string `json:"error"`
	RoomID      string `json:"roomId"`
	RoomName    string `json:"roomName"`
	RoomCode    string `json:"roomCode"`
	PlayerID    string `json:"playerId"`
	PlayerToken string `json:"playerToken"`
}

type RejoinGameRequest struct {
	RoomID      string `json:"roomId"`
	PlayerID    string `json:"playerId"`
	PlayerToken string `json:"playerToken"`
}

type RejoinGameResponse struct {
	Success      bool   `json:"success"`
	Error        string `json:"error"`
	RoomName     string `json:"roomName"`
	RoomCode     string `json:"roomCode"`
	RoomPassword string `json:"roomPassword"`
	PlayerName   string `json:"playerName"`
	PlayerID     string `json:"playerId"`
	MapTheme     string `json:"mapTheme"` // Art to draw the room with
}

type KeyStatusRequest struct {
	Key    string `json:"key"`    // Key that changed (W, A, S, D, SPACE)
	IsDown bool   `json:"isDown"` // True when pressed, false when released
}

type ClientStateRequest struct {
	Direction float64 `json:"dir"` // Direction in radians
}

// ItemVoteRequest is the vote of a dead player on the kind of the next item
type ItemVoteRequest struct {
	Kind string `json:"kind"` // One of the candidates of the vote
}

type PlayerClickRequest struct {
	X      float64 `json:"x"`      // Click position X
	Y      float64 `json:"y"`      // Click position Y
	IsDown bool    `json:"isDown"` // True for mouse down, false for mouse up
	Button int     `json:"button"` // 0 for left click, 2 for right click
}

type GameUpdateEvent struct {
	Type game_objects.EventType `json:"type"`
	Data map[string]interface{} `json:"data"`
	// PlayerPositions says which positions in Data are those of players. See GameUpdate.For
	PlayerPositions []game_objects.PlayerPosition `json:"-"`
}

type GameUpdate struct {
	// Seq grows with each update of a room. Of two updates, the one whose states were
	// read later has the higher one, so a client can tell which is newer.
	Seq int64 `json:"seq"`
	// SimTimeMs is the room's sim clock when the states were read, the time base of the
	// times in them. It can be apart from the wall clock, the server's own included.
	SimTimeMs    int64                             `json:"simTimeMs"`
	FullUpdate   bool                              `json:"fullUpdate"`
	ObjectStates map[string]map[string]interface{} `json:"objectStates"` // Map of ObjectID -> ObjectState
	Events       []GameUpdateEvent                 `json:"events"`       // List of events
	// Training mode state (only included when training mode is enabled)
	TrainingComplete bool               `json:"trainingComplete,omitempty"` // True when training completion conditions are met
	TrainingInfo     *TrainingStateInfo `json:"trainingInfo,omitempty"`     // Training metadata for spectators
	// Match is the score, in every update of a match room and in no other
	Match *MatchStateInfo `json:"match,omitempty"`
	// MapTheme is the theme of the map the states were read on, the art to draw it with. Every
	// full update has it, so that it changes with the blocks; other updates leave it out
	MapTheme string `json:"mapTheme,omitempty"`
	// RoomEffects are the effects of room items that act on everyone in the room, each kind
	// with the sim time in milliseconds, in the unit of SimTimeMs, at which it ends. Every
	// update has them, so that a player who joins sees them; it is left out when none acts
	RoomEffects map[string]float64 `json:"roomEffects,omitempty"`
	// Cloaked is what the other players get in place of the state of each cloaked player, by
	// its ID. The rest of the update is the truth, for spectators only: send a player what For
	// returns
	Cloaked map[string]map[string]interface{} `json:"-"`
	// GameMasterID is the ID of the player who may manage the room's bots. Every full update has
	// it, and leaves it out while the room has none; other updates always leave it out
	GameMasterID string `json:"gameMasterId,omitempty"`
	// Settings are the room's settings. Every full update of a room that is not a training room
	// has them; other updates, and every update of a training room, leave them out
	Settings *RoomSettings `json:"settings,omitempty"`
	// PendingSettings are the settings the game master changed during a round of a match, which
	// wait for the next round, written as Settings, with the room's name. A full update has them
	// while some wait; other updates always leave them out
	PendingSettings *RoomSettings `json:"pendingSettings,omitempty"`
}

// RoomSettings are a room's choices, written as a request to create the room would write them,
// so that sending them back unchanged asks for the same room (see POST /api/createGame).
type RoomSettings struct {
	// RoomName is the room's name. A full update always has it. In a change of settings it may be
	// left out, which keeps the name; a request to create a game carries it apart from the settings
	RoomName string `json:"roomName,omitempty"`
	// RoundsToWin is left out in free play
	RoundsToWin int  `json:"roundsToWin,omitempty"`
	MapRotation bool `json:"mapRotation"`
	SuddenDeath bool `json:"suddenDeath"`
	// Teams is there only in a match room with teams
	Teams     bool `json:"teams,omitempty"`
	ItemDrops bool `json:"itemDrops"`
	// ItemKinds are the kinds that drop, only when the room was limited to some of them
	ItemKinds []string `json:"itemKinds,omitempty"`
	// ItemDropIntervalSec is 0 for the default wait, and left out without item drops
	ItemDropIntervalSec *int `json:"itemDropIntervalSec,omitempty"`
	// DisabledFeatures are the optional features that are off, sorted, and left out when none is
	DisabledFeatures []string `json:"disabledFeatures,omitempty"`
	// MapType is a map the game master chooses, as mapType on POST /api/createGame names it: a
	// one-off choice, not a setting, so the settings of a full update never have it, and a change
	// without it keeps the map. Only a change of settings and pendingSettings, for a map that waits
	// for the next round, have it
	MapType string `json:"mapType,omitempty"`
}

// For returns the update as a player may see it: every other player that is cloaked has the
// state from Cloaked, and is at that place in the events too. The events that only tell what
// such a player does are left out. It does not change u, which it returns itself if nobody else
// is cloaked.
func (u *GameUpdate) For(playerID string) *GameUpdate {
	hidden := maps.Clone(u.Cloaked)
	delete(hidden, playerID)
	if len(hidden) == 0 {
		return u
	}
	view := *u
	view.ObjectStates = HideCloaked(u.ObjectStates, hidden)
	view.Events = slices.DeleteFunc(slices.Clone(u.Events), func(event GameUpdateEvent) bool {
		return event.tellsActionOf(hidden)
	})
	for i, event := range view.Events {
		view.Events[i].Data = event.hide(hidden)
	}
	return &view
}

// HideCloaked returns states with those of the players in hidden replaced by the ones there.
func HideCloaked(states, hidden map[string]map[string]interface{}) map[string]map[string]interface{} {
	view := maps.Clone(states)
	for id, state := range hidden {
		// An update need not name every player, and has nil for one that left
		if view[id] != nil {
			view[id] = state
		}
	}
	return view
}

// tellsActionOf reports whether all that the event says is what a player in hidden does: that it
// caught an arrow, ran into a block, or was thrown up by a jump pad.
func (e GameUpdateEvent) tellsActionOf(hidden map[string]map[string]interface{}) bool {
	switch e.Type {
	case game_objects.EventArrowCaught, game_objects.EventObjectCollision, game_objects.EventJumpPadUsed:
	default:
		return false
	}
	return slices.ContainsFunc(e.PlayerPositions, func(position game_objects.PlayerPosition) bool {
		_, isHidden := hidden[position.PlayerID]
		return isHidden
	})
}

// hide returns the event's data with each position of a player in hidden replaced by the one in
// its state there.
func (e GameUpdateEvent) hide(hidden map[string]map[string]interface{}) map[string]interface{} {
	data := maps.Clone(e.Data)
	for _, position := range e.PlayerPositions {
		state, isHidden := hidden[position.PlayerID]
		if _, exists := data[position.XKey]; !isHidden || !exists {
			continue
		}
		data[position.XKey] = state[constants.StateX]
		data[position.YKey] = state[constants.StateY]
	}
	return data
}

// MatchPhase says what a match room is doing
type MatchPhase string

const (
	MatchPhaseWaiting   MatchPhase = "waiting"    // For a second player
	MatchPhaseCountdown MatchPhase = "countdown"  // The start of a round, in which nobody can act
	MatchPhasePlaying   MatchPhase = "playing"    // A round: a dead player stays dead
	MatchPhaseRoundOver MatchPhase = "round_over" // The result of a round, before the next one
	MatchPhaseMatchOver MatchPhase = "match_over" // The result of the match, before a new one
	// MatchPhasePaused follows match_over while the game master changes the settings, before a
	// new match. It has no end time
	MatchPhasePaused MatchPhase = "paused"
)

// MatchStateInfo says how the match of a match room stands
type MatchStateInfo struct {
	Phase       MatchPhase `json:"phase"`
	Round       int        `json:"round"` // From 1, and 0 while waiting
	RoundsToWin int        `json:"roundsToWin"`
	// CountdownEndMs is the sim time at which the countdown ends, in the unit of SimTimeMs,
	// and 0 in the other phases
	CountdownEndMs int64 `json:"countdownEndMs,omitempty"`
	// The winner of the round or match that is over, also after it left, also while paused,
	// unless the game master changed the teams during the pause. Empty in a draw and in the other
	// phases
	WinnerID   string `json:"winnerId"`
	WinnerName string `json:"winnerName"`
	// WinnerTeam is the team that won the round or match that is over, in a room with teams,
	// where WinnerID and WinnerName are empty. Kept while paused, unless the game master changed
	// the teams during the pause. Left out in a draw, in the other phases and in a room without
	// teams
	WinnerTeam int          `json:"winnerTeam,omitempty"`
	Scores     []MatchScore `json:"scores"` // Of the players in the room, in join order
	// Awards are given when a match is won, in the order of the award kinds, and kept through
	// match_over and paused, unless the game master changed the teams during the pause. Left out
	// in the other phases and when there are none
	Awards []MatchAward `json:"awards,omitempty"`
	// Lava is how the lava rises in this round, while playing in a room with sudden death
	Lava *LavaInfo `json:"lava,omitempty"`
	// ItemVote is the vote of the dead players on the kind of the next item, while one is open
	ItemVote *ItemVoteInfo `json:"itemVote,omitempty"`
}

// ItemVoteInfo is the vote of the dead players on the kind of the next item
type ItemVoteInfo struct {
	// Kinds are the candidates, the kinds the vote is about
	Kinds []string `json:"kinds"`
	// EndMs is the sim time at which the item is due, in the unit of SimTimeMs
	EndMs int64 `json:"endMs"`
}

// The kinds of award, in the order an update lists them
const (
	AwardCatches   = "catches"    // Most arrows caught
	AwardStomps    = "stomps"     // Most kills by stomping
	AwardShots     = "shots"      // Most arrows shot
	AwardDashes    = "dashes"     // Most dashes
	AwardSelfKills = "self_kills" // Most self-kills: deaths whose killer is the victim
)

// MatchAward names the one player in the room with the highest count of something in the
// match that is over
type MatchAward struct {
	Kind     string `json:"kind"`
	PlayerID string `json:"playerId"`
	Name     string `json:"name"`
	Count    int    `json:"count"`
}

// LavaInfo says how the surface of the lava moves in a round: evenly from FromY at StartMs to ToY
// at EndMs. The times are sim times in milliseconds, in the unit of GameUpdate.SimTimeMs
type LavaInfo struct {
	StartMs int64   `json:"startMs"`
	EndMs   int64   `json:"endMs"`
	FromY   float64 `json:"fromY"`
	ToY     float64 `json:"toY"`
}

// MatchScore is one player's rounds won in the match
type MatchScore struct {
	PlayerID string `json:"playerId"`
	Name     string `json:"name"`
	// Team is the player's team, 1 or 2, in a room with teams, and left out in other rooms
	Team int `json:"team,omitempty"`
	// Wins are those of the player, or in a room with teams those of its team
	Wins int `json:"wins"`
}

// TrainingStateInfo contains training-specific information for spectators
type TrainingStateInfo struct {
	Episode        int     `json:"episode"`        // Current training episode
	TotalKills     int     `json:"totalKills"`     // Total kills this episode
	ElapsedTime    float64 `json:"elapsedTime"`    // Seconds since episode start
	TickMultiplier float64 `json:"tickMultiplier"` // Current tick speed multiplier
}

type SpectatorUpdate struct {
	Spectators []string `json:"spectators"`
}

// ExitGameRequest is sent when a player wants to exit a game
type ExitGameRequest struct {
}

type ExitGameResponse struct {
	Success bool   `json:"success"`
	Error   string `json:"error"`
}

// ErrorMessage is sent when an error occurs
type ErrorMessage struct {
	Message string `json:"message"`
}

// BotAction represents a single bot action (key, click, or direction)
type BotAction struct {
	Type      string  `json:"type"`                // "key", "click", or "direction"
	Key       string  `json:"key,omitempty"`       // For key actions: W/A/S/D/SPACE
	IsDown    bool    `json:"isDown,omitempty"`    // For key/click actions
	X         float64 `json:"x,omitempty"`         // For click actions
	Y         float64 `json:"y,omitempty"`         // For click actions
	Button    int     `json:"button,omitempty"`    // For click actions: 0=left, 2=right
	Direction float64 `json:"direction,omitempty"` // For direction actions (radians)
}

// BotActionRequest represents a request to submit bot actions
type BotActionRequest struct {
	Actions []BotAction `json:"actions"`
}

// BotActionResponse represents the response to a bot action request
type BotActionResponse struct {
	Success          bool   `json:"success"`
	ActionsProcessed int    `json:"actionsProcessed,omitempty"`
	Timestamp        int64  `json:"timestamp,omitempty"`
	Error            string `json:"error,omitempty"`
}
