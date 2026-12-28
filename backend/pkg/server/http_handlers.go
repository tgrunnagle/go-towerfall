package server

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
	"io"
	"log"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

// writeJSON writes a JSON response to the http.ResponseWriter. It encodes before
// writing, so a value that cannot be encoded (e.g. one holding a NaN) yields a
// 500 with an error message instead of a 200 with an empty body.
func writeJSON(w http.ResponseWriter, v interface{}) {
	body, err := json.Marshal(v)
	if err != nil {
		log.Printf("Failed to encode JSON response: %v", err)
		http.Error(w, "failed to encode response: "+err.Error(), http.StatusInternalServerError)
		return
	}
	if _, err := w.Write(append(body, '\n')); err != nil {
		log.Printf("Failed to write JSON response: %v", err)
	}
}

// errSteppedRoomInput is the error the legacy input endpoints return for a stepped room.
const errSteppedRoomInput = "room is a stepped room; send its input through POST /api/training/step"

// roomFullMessage is the error in the response to a join or a bot that a full room refuses.
const roomFullMessage = "Room is full"

// notGameMasterMessage is the error for a player of the room who asks for what only its game
// master may do.
const notGameMasterMessage = "Only the game master can do that"

// MaxPlayerNameLength is the most characters a player name may have. The score of a match
// repeats the names in every update.
const MaxPlayerNameLength = 64

// HandleGetMaps handles HTTP requests to get available maps
func (s *Server) HandleGetMaps(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow GET requests
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, map[string]interface{}{
			"error": "Method not allowed",
		})
		return
	}

	// Get all map metadata
	metadata, err := game_maps.GetAllMapsMetadata()
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, map[string]interface{}{
			"error": fmt.Sprintf("Failed to get maps: %v", err),
		})
		return
	}

	// Convert metadata to response format
	maps := make([]MapInfo, 0, len(metadata))
	for _, md := range metadata {
		// Get map type from metadata
		mapType := strings.TrimPrefix(string(md.MapType), "meta/")
		mapType = strings.TrimSuffix(mapType, filepath.Ext(mapType))
		canvasSizeX := int(float64(md.ViewSize.X) * float64(constants.BlockSizeUnitPixels))
		canvasSizeY := int(float64(md.ViewSize.Y) * float64(constants.BlockSizeUnitPixels))
		layout, err := md.ViewLayout()
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			writeJSON(w, map[string]interface{}{
				"error": fmt.Sprintf("Failed to get maps: %v", err),
			})
			return
		}

		maps = append(maps, MapInfo{
			Type:        mapType,
			Name:        md.MapName,
			CanvasSizeX: canvasSizeX,
			CanvasSizeY: canvasSizeY,
			Theme:       md.Theme,
			Layout:      layout,
		})
	}

	// Send response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, GetMapsResponse{
		Maps: maps,
	})
}

// GetItemsResponse represents the response to a request for the item kinds
type GetItemsResponse struct {
	Items []game_objects.ItemKind `json:"items"`
}

// HandleGetItems handles HTTP requests to get the kinds of items that can drop
func (s *Server) HandleGetItems(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow GET requests
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, map[string]interface{}{
			"error": "Method not allowed",
		})
		return
	}

	writeJSON(w, GetItemsResponse{Items: game_objects.ItemKinds()})
}

// CreateGameRequest represents the request to create a new game
type CreateGameHTTPRequest struct {
	PlayerName string `json:"playerName"`
	RoomName   string `json:"roomName"`
	MapType    string `json:"mapType"`
	// Training mode options (all optional)
	TrainingMode        bool    `json:"trainingMode,omitempty"`
	TickMultiplier      float64 `json:"tickMultiplier,omitempty"`      // e.g., 10.0 for 10x speed; above 1 only with TRAINING_STEP_API_ENABLED=true
	MaxGameDurationSec  int     `json:"maxGameDurationSec,omitempty"`  // Auto-terminate after N seconds
	DisableRespawnTimer bool    `json:"disableRespawnTimer,omitempty"` // Instant respawn for faster episodes
	DisableRespawn      bool    `json:"disableRespawn,omitempty"`      // The dead stay dead until the room is reset; only with stepped
	MaxKills            int     `json:"maxKills,omitempty"`            // End game after N total kills
	// Stepped makes a stepped room, which advances only through POST /api/training/step.
	// It requires trainingMode and a server started with TRAINING_STEP_API_ENABLED=true.
	Stepped bool `json:"stepped,omitempty"`
	// Seed seeds the room's random source; without it the room seeds itself from real entropy.
	Seed *int64 `json:"seed,omitempty"`
	// ItemDrops makes items appear during play. Outside a stepped room it cannot be combined
	// with trainingMode, nor with seed, which would tell whoever picked it where the next item
	// drops. A stepped room takes it with or without seed.
	ItemDrops bool `json:"itemDrops,omitempty"`
	// ItemKinds are the kinds of items that drop, from GET /api/items; without it every kind
	// does. It requires itemDrops.
	ItemKinds []string `json:"itemKinds,omitempty"`
	// ItemDropIntervalSec is how many seconds after the start, or after the last item was
	// taken, the next item appears. 0 is the default of 10. It requires itemDrops.
	ItemDropIntervalSec int `json:"itemDropIntervalSec,omitempty"`
	// RoundsToWin makes a match room, where the first player to win that many rounds wins
	// the match. 0 is free play. It cannot be combined with trainingMode.
	RoundsToWin int `json:"roundsToWin,omitempty"`
	// MapRotation gives every round but the first a new map; mapType is the map of the first
	// round. It requires roundsToWin.
	MapRotation bool `json:"mapRotation,omitempty"`
	// SuddenDeath makes lava rise late in every round. It requires roundsToWin, except in a
	// stepped room, where the lava rises late in every episode.
	SuddenDeath bool `json:"suddenDeath,omitempty"`
	// LavaDelaySec is how many seconds after each reset the lava of a stepped room with sudden
	// death begins to rise, 0 to 60. Without it the lava waits 40 s, as in a round. It requires
	// suddenDeath and stepped.
	LavaDelaySec *int `json:"lavaDelaySec,omitempty"`
	// Teams makes two teams play, where nobody can harm a teammate: in a match room the last team
	// standing wins a round, and in a stepped room each join may name its team. It requires
	// roundsToWin or stepped.
	Teams bool `json:"teams,omitempty"`
	// DisabledFeatures are the optional features that are off, each named once; without it every
	// one is on. comeback_shields, item_vote and awards require roundsToWin, and a non-empty list
	// cannot be combined with trainingMode, except in a stepped room.
	DisabledFeatures []string `json:"disabledFeatures,omitempty"`
}

// CreateGameResponse represents the response to a create game request
type CreateGameHTTPResponse struct {
	Success      bool   `json:"success"`
	PlayerID     string `json:"playerId,omitempty"`
	PlayerToken  string `json:"playerToken,omitempty"`
	RoomID       string `json:"roomId,omitempty"`
	RoomCode     string `json:"roomCode,omitempty"`
	RoomName     string `json:"roomName,omitempty"`
	RoomPassword string `json:"roomPassword,omitempty"`
	CanvasSizeX  int    `json:"canvasSizeX,omitempty"`
	CanvasSizeY  int    `json:"canvasSizeY,omitempty"`
	Error        string `json:"error,omitempty"`
	// Training mode settings (returned when training mode is enabled)
	TrainingMode        bool    `json:"trainingMode,omitempty"`
	TickMultiplier      float64 `json:"tickMultiplier,omitempty"`
	MaxGameDurationSec  int     `json:"maxGameDurationSec,omitempty"`
	DisableRespawnTimer bool    `json:"disableRespawnTimer,omitempty"`
	DisableRespawn      bool    `json:"disableRespawn,omitempty"`
	MaxKills            int     `json:"maxKills,omitempty"`
	Stepped             bool    `json:"stepped,omitempty"`
}

// JoinGameRequest represents the request to join an existing game
type JoinGameHTTPRequest struct {
	PlayerName   string `json:"playerName"`
	RoomCode     string `json:"roomCode"`
	RoomPassword string `json:"roomPassword"`
	IsSpectator  bool   `json:"isSpectator,omitempty"`
	// IsBot joins as a bot player, see ConnectedPlayer.IsBot. It cannot be combined with
	// isSpectator
	IsBot bool `json:"isBot,omitempty"`
	// Team is the team the player joins, 1 or 2, in a stepped room with teams; without it the
	// player joins the smaller team. Any other room refuses it, and so does a spectator
	Team *int `json:"team,omitempty"`
}

// JoinGameResponse represents the response to a join game request
type JoinGameHTTPResponse struct {
	Success     bool   `json:"success"`
	PlayerID    string `json:"playerId,omitempty"`
	PlayerToken string `json:"playerToken,omitempty"`
	RoomID      string `json:"roomId,omitempty"`
	RoomCode    string `json:"roomCode,omitempty"`
	IsSpectator bool   `json:"isSpectator"`
	CanvasSizeX int    `json:"canvasSizeX,omitempty"`
	CanvasSizeY int    `json:"canvasSizeY,omitempty"`
	Error       string `json:"error,omitempty"`
	// Training mode settings (returned when joining a training game as spectator)
	TrainingMode       bool    `json:"trainingMode,omitempty"`
	TickMultiplier     float64 `json:"tickMultiplier,omitempty"`
	MaxGameDurationSec int     `json:"maxGameDurationSec,omitempty"`
	MaxKills           int     `json:"maxKills,omitempty"`
}

// GetRoomStateResponse represents the response to a room state request
type GetRoomStateResponse struct {
	Success   bool   `json:"success"`
	RoomID    string `json:"roomId,omitempty"`
	Timestamp string `json:"timestamp,omitempty"`
	// SimTimeMs is the room's sim clock when the states were read (see types.GameUpdate)
	SimTimeMs    *int64                            `json:"simTimeMs,omitempty"`
	ObjectStates map[string]map[string]interface{} `json:"objectStates,omitempty"`
	Error        string                            `json:"error,omitempty"`
}

// ResetGameHTTPRequest represents the request to reset a game room
type ResetGameHTTPRequest struct {
	RoomPassword string `json:"roomPassword,omitempty"`
}

// ResetGameHTTPResponse represents the response to a reset game request
type ResetGameHTTPResponse struct {
	Success bool   `json:"success"`
	Error   string `json:"error,omitempty"`
}

// AddBotRequest represents the request to add a bot to a game room
type AddBotRequest struct {
	Difficulty string `json:"difficulty,omitempty"` // "easy", "medium" or "hard"; instead of botType
	BotType    string `json:"botType,omitempty"`    // "rule_based" or "neural_network"; instead of difficulty
	ModelID    string `json:"modelId,omitempty"`    // For neural_network bots
	Generation *int   `json:"generation,omitempty"` // Alternative to modelId
	PlayerName string `json:"playerName,omitempty"` // Bot's display name (default: "Bot")
}

// AddBotResponse represents the response when adding a bot
type AddBotResponse struct {
	Success bool   `json:"success"`
	BotID   string `json:"botId,omitempty"`
	Error   string `json:"error,omitempty"`
}

// RemoveBotResponse represents the response when removing a bot
type RemoveBotResponse struct {
	Success bool   `json:"success"`
	Error   string `json:"error,omitempty"`
}

// botServiceSpawnRequest is the internal request format for Bot Service
type botServiceSpawnRequest struct {
	RoomCode     string              `json:"room_code"`
	RoomPassword string              `json:"room_password"`
	BotConfig    botServiceBotConfig `json:"bot_config"`
}

type botServiceBotConfig struct {
	Difficulty string `json:"difficulty,omitempty"`
	BotType    string `json:"bot_type,omitempty"`
	ModelID    string `json:"model_id,omitempty"`
	Generation *int   `json:"generation,omitempty"`
	PlayerName string `json:"player_name"`
}

// botServiceSpawnResponse is the response format from Bot Service
type botServiceSpawnResponse struct {
	Success bool   `json:"success"`
	BotID   string `json:"bot_id,omitempty"`
	Error   string `json:"error,omitempty"`
}

// botServiceRemoveResponse is the response format from Bot Service for remove operations
type botServiceRemoveResponse struct {
	Success bool   `json:"success"`
	Error   string `json:"error,omitempty"`
}

// validatePlayerName checks the length of a player name.
func validatePlayerName(name string) error {
	if utf8.RuneCountInString(name) > MaxPlayerNameLength {
		return fmt.Errorf("PlayerName must have at most %d characters", MaxPlayerNameLength)
	}
	return nil
}

// botDifficultyMarks are the ends that the Bot Service gives the name of a bot, by its difficulty
// (DIFFICULTY_MARKS in bot2/src/bot/service/difficulties.py).
var botDifficultyMarks = map[string]string{
	"easy":   " (E)",
	"medium": " (M)",
	"hard":   " (H)",
}

// nameAsShown returns a name with every space as " ", and without the invisible format
// characters and the spaces at its end, none of which a player can tell from a name without them.
func nameAsShown(name string) string {
	shown := strings.Map(func(r rune) rune {
		switch {
		case unicode.IsSpace(r):
			return ' '
		case unicode.Is(unicode.Cf, r):
			return -1
		}
		return r
	}, name)
	return strings.TrimRight(shown, " ")
}

// validateAddBotRequest checks what a request to add a bot asks for.
func validateAddBotRequest(req *AddBotRequest) error {
	mark := ""
	switch {
	case req.Difficulty != "" && req.BotType != "":
		return errors.New("difficulty cannot be combined with botType")
	case req.Difficulty != "":
		var ok bool
		if mark, ok = botDifficultyMarks[req.Difficulty]; !ok {
			return errors.New("difficulty must be 'easy', 'medium' or 'hard'")
		}
		if req.ModelID != "" || req.Generation != nil {
			return errors.New("difficulty cannot be combined with modelId or generation")
		}
	case req.BotType == "":
		return errors.New("difficulty or botType is required")
	case req.BotType != "rule_based" && req.BotType != "neural_network":
		return errors.New("Invalid botType. Must be 'rule_based' or 'neural_network'") //nolint:staticcheck // ST1005: the text is the API's error message
	}

	// Only the Bot Service gives a bot a mark, so that a mark is always true
	shownName := nameAsShown(req.PlayerName)
	for _, taken := range botDifficultyMarks {
		if strings.HasSuffix(shownName, taken) {
			return fmt.Errorf("PlayerName cannot end in %q", taken)
		}
	}
	// The bot's own join checks its whole name too. Checking here first saves the Bot Service
	// the work
	if validatePlayerName(req.PlayerName+mark) != nil {
		return fmt.Errorf("PlayerName must have at most %d characters", MaxPlayerNameLength-len(mark))
	}
	return nil
}

// validateRounds checks the rounds that a request to create a game asks for.
func validateRounds(req *CreateGameHTTPRequest) error {
	if req.RoundsToWin < 0 || req.RoundsToWin > MaxRoundsToWin {
		return fmt.Errorf("roundsToWin must be between 0 and %d", MaxRoundsToWin)
	}
	if req.RoundsToWin > 0 && req.TrainingMode {
		return errors.New("roundsToWin cannot be combined with trainingMode")
	}
	if req.MapRotation && req.RoundsToWin == 0 {
		return errors.New("mapRotation requires roundsToWin")
	}
	if req.SuddenDeath && req.RoundsToWin == 0 && !req.Stepped {
		return errors.New("suddenDeath requires roundsToWin")
	}
	if req.LavaDelaySec != nil {
		switch {
		case *req.LavaDelaySec < 0 || *req.LavaDelaySec > MaxLavaDelaySec:
			return fmt.Errorf("lavaDelaySec must be between 0 and %d", MaxLavaDelaySec)
		case !req.SuddenDeath || !req.Stepped:
			return errors.New("lavaDelaySec requires suddenDeath and stepped")
		}
	}
	if req.Teams && req.RoundsToWin == 0 && !req.Stepped {
		return errors.New("teams requires roundsToWin or stepped")
	}
	return nil
}

// validateItemDrops checks the item drops that a request to create a game asks for. A stepped
// room takes them with or without a seed: it takes no WebSocket input and only the training step
// API advances it, so whoever knows its seed can use it in no game that people play.
func validateItemDrops(req *CreateGameHTTPRequest) error {
	if req.ItemDrops && !req.Stepped && (req.TrainingMode || req.Seed != nil) {
		return errors.New("itemDrops cannot be combined with trainingMode or seed")
	}
	if req.ItemDropIntervalSec < 0 || req.ItemDropIntervalSec > MaxItemDropIntervalSec {
		return fmt.Errorf("itemDropIntervalSec must be between 0 and %d", MaxItemDropIntervalSec)
	}
	if req.ItemDropIntervalSec > 0 && !req.ItemDrops {
		return errors.New("itemDropIntervalSec requires itemDrops")
	}
	if req.ItemKinds == nil {
		return nil
	}
	if !req.ItemDrops {
		return errors.New("itemKinds requires itemDrops")
	}
	if len(req.ItemKinds) == 0 {
		return errors.New("itemKinds must name at least one kind")
	}
	for i, kind := range req.ItemKinds {
		if !slices.ContainsFunc(game_objects.ItemKinds(), func(k game_objects.ItemKind) bool { return k.Kind == kind }) {
			return fmt.Errorf("itemKinds has an unknown kind %q", kind)
		}
		if slices.Contains(req.ItemKinds[:i], kind) {
			return fmt.Errorf("itemKinds has the kind %q more than once", kind)
		}
	}
	return nil
}

// itemDropOptions returns the room options for the item drops that a valid request asks for.
func itemDropOptions(req *CreateGameHTTPRequest) []RoomOption {
	if !req.ItemDrops {
		return nil
	}
	return []RoomOption{
		WithItemDrops(req.ItemKinds...),
		WithItemDropInterval(time.Duration(req.ItemDropIntervalSec) * time.Second),
	}
}

// HandleCreateGame handles HTTP requests to create a new game
func (s *Server) HandleCreateGame(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow POST requests
	if r.Method != "POST" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Parse request body
	var req CreateGameHTTPRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   "Invalid request format",
		})
		return
	}

	// Validate request
	if req.PlayerName == "" || req.RoomName == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   "PlayerName and RoomName are required",
		})
		return
	}
	if err := cmp.Or(validatePlayerName(req.PlayerName), validateRoomName(req.RoomName), validateRounds(&req), validateItemDrops(&req), validateDisabledFeatures(&req)); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}

	// Build training options if training mode is enabled
	var trainingOptions *TrainingOptions
	if req.TrainingMode {
		// Validate training parameters
		// Note: Max multiplier is 20x because DefaultTickInterval (20ms) / MinTickInterval (1ms) = 20.
		// The issue spec mentions 1.0-100.0, but the server's MinTickInterval of 1ms limits practical max to 20x.
		if req.TickMultiplier != 0 && (req.TickMultiplier < 1.0 || req.TickMultiplier > 20.0) {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, CreateGameHTTPResponse{
				Success: false,
				Error:   "tickMultiplier must be between 1.0 and 20.0",
			})
			return
		}
		// An accelerated room costs about as much as tickMultiplier rooms
		if req.TickMultiplier > 1 && !s.trainingStepAPIEnabled {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, CreateGameHTTPResponse{
				Success: false,
				Error:   fmt.Sprintf("a tickMultiplier above 1 is disabled on this server; start it with %s=true to enable it", TrainingStepAPIEnvVar),
			})
			return
		}
		if req.MaxGameDurationSec < 0 || req.MaxGameDurationSec > 3600 {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, CreateGameHTTPResponse{
				Success: false,
				Error:   "maxGameDurationSec must be between 0 and 3600",
			})
			return
		}
		if req.MaxKills < 0 {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, CreateGameHTTPResponse{
				Success: false,
				Error:   "maxKills must be non-negative",
			})
			return
		}

		trainingOptions = &TrainingOptions{
			Enabled:             true,
			TickMultiplier:      req.TickMultiplier,
			MaxGameDurationSec:  req.MaxGameDurationSec,
			DisableRespawnTimer: req.DisableRespawnTimer,
			DisableRespawn:      req.DisableRespawn,
			MaxKills:            req.MaxKills,
		}
	}

	// A stepped room is a training room, and exists only when the server allows it
	if req.Stepped && !req.TrainingMode {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   "stepped requires trainingMode",
		})
		return
	}
	if req.Stepped && !s.trainingStepAPIEnabled {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   fmt.Sprintf("stepped rooms are disabled on this server; start it with %s=true to enable them", TrainingStepAPIEnvVar),
		})
		return
	}

	if req.DisableRespawn && !req.Stepped {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   "disableRespawn requires stepped",
		})
		return
	}

	// Validate map type before creating the game
	if !game_maps.IsValidMapType(req.MapType) {
		validTypes, _ := game_maps.GetValidMapTypes()
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   fmt.Sprintf("invalid mapType '%s', valid types are: %v", req.MapType, validTypes),
		})
		return
	}

	// A create counts only if neither limit refuses it. The rate comes first: it can say
	// when to try again. The open rooms are checked again when the room is added, but a client
	// that has too many should not cost the server a room
	client := s.limits.clientOf(r)
	giveBack, wait := s.limits.count(client, limitCreate)
	if wait > 0 {
		setRetryAfter(w, wait)
		w.WriteHeader(http.StatusTooManyRequests)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   tooManyRequestsMessage,
		})
		return
	}
	refuseOpenRooms := func() {
		giveBack()
		s.limits.reportOpenRooms(client)
		w.WriteHeader(http.StatusTooManyRequests)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   tooManyOpenRoomsMessage,
		})
	}
	if s.roomManager.HasMaxOpenRooms(client) {
		refuseOpenRooms()
		return
	}

	// Create game with specified map type and training options
	mapType := game_maps.MapType("meta/" + req.MapType + ".json")
	roomOptions := []RoomOption{withSIEMEvents(s.siem), withCreator(client)}
	if req.Stepped {
		roomOptions = append(roomOptions, AsStepped())
	}
	if req.Seed != nil {
		roomOptions = append(roomOptions, WithSeed(*req.Seed))
	}
	roomOptions = append(roomOptions, itemDropOptions(&req)...)
	if req.RoundsToWin > 0 {
		roomOptions = append(roomOptions, WithRounds(req.RoundsToWin))
	}
	if req.MapRotation {
		roomOptions = append(roomOptions, WithMapRotation())
	}
	if req.SuddenDeath {
		roomOptions = append(roomOptions, WithSuddenDeath())
	}
	if req.LavaDelaySec != nil {
		roomOptions = append(roomOptions, WithLavaDelay(time.Duration(*req.LavaDelaySec)*time.Second))
	}
	if req.Teams {
		roomOptions = append(roomOptions, WithTeams())
	}
	if len(req.DisabledFeatures) > 0 {
		roomOptions = append(roomOptions, WithDisabledFeatures(req.DisabledFeatures...))
	}
	room, player, err := NewGameWithPlayerAndTrainingConfig(req.RoomName, req.PlayerName, mapType, nil, trainingOptions, roomOptions...)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}
	// Reported before anyone can find the room, so that no other event of it comes first
	reportCreated := func() {
		// The map type was checked above, so it is the name of one of the server's maps
		s.siem.roomCreated(room, req.MapType)
		s.siem.playerJoined(room, player.ID, false)
	}
	if s.beforeAddRoom != nil {
		s.beforeAddRoom()
	}
	err = s.addRoomWithFreeCode(r.Context(), room, reportCreated)
	switch {
	case err == nil:
	case errors.Is(err, errTooManyOpenRooms):
		refuseOpenRooms()
		return
	case errors.Is(err, errTooManyRooms) && room.IsStepped():
		w.WriteHeader(http.StatusTooManyRequests)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   fmt.Sprintf("at most %d stepped rooms may exist at once", MaxSteppedRooms),
		})
		return
	case errors.Is(err, errTooManyRooms), errors.Is(err, errNoFreeRoomCode):
		w.WriteHeader(http.StatusServiceUnavailable)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   "The server is full, try again later",
		})
		return
	default:
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, CreateGameHTTPResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}

	s.serverLock.Lock()
	s.lastActivity[room.ID] = time.Now()
	s.serverLock.Unlock()

	// Build response
	canvasSizeX, canvasSizeY := room.currentMap().GetCanvasSize()
	response := CreateGameHTTPResponse{
		Success:      true,
		RoomID:       room.ID,
		RoomCode:     room.RoomCode,
		RoomName:     room.RoomName(),
		RoomPassword: room.Password,
		PlayerID:     player.ID,
		PlayerToken:  player.Token,
		CanvasSizeX:  canvasSizeX,
		CanvasSizeY:  canvasSizeY,
	}

	// Include training settings in response if training mode is enabled
	if room.TrainingOptions != nil && room.TrainingOptions.Enabled {
		response.TrainingMode = true
		// Return the actual applied tick multiplier (from room.TickMultiplier) rather than the
		// requested value, as the room may have applied defaults or constraints
		response.TickMultiplier = room.TickMultiplier
		response.MaxGameDurationSec = room.TrainingOptions.MaxGameDurationSec
		response.DisableRespawnTimer = room.TrainingOptions.DisableRespawnTimer
		response.DisableRespawn = room.TrainingOptions.DisableRespawn
		response.MaxKills = room.TrainingOptions.MaxKills
		response.Stepped = room.IsStepped()
	}

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, response)

	log.Printf("Created game room %s with code %s via HTTP API", room.ID, room.RoomCode)
	log.Printf("Player %s joined game room %s via HTTP API", player.ID, room.ID)
}

// HandleJoinGame handles HTTP requests to join an existing game
func (s *Server) HandleJoinGame(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow POST requests
	if r.Method != "POST" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Parse request body, and keep what was read of it for passing the request on
	var req JoinGameHTTPRequest
	var readBody bytes.Buffer
	if err := json.NewDecoder(io.TeeReader(r.Body, &readBody)).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   "Invalid request format",
		})
		return
	}

	// Validate request
	if req.PlayerName == "" || req.RoomCode == "" || req.RoomPassword == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   "PlayerName, RoomCode, and RoomPassword are required",
		})
		return
	}
	if err := validatePlayerName(req.PlayerName); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}

	if req.IsBot && req.IsSpectator {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   "isBot cannot be combined with isSpectator",
		})
		return
	}
	team := game_objects.NoTeam
	if req.Team != nil {
		team = *req.Team
		if team != game_objects.Team1 && team != game_objects.Team2 {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, JoinGameHTTPResponse{
				Success: false,
				Error:   "team must be 1 or 2",
			})
			return
		}
		if req.IsSpectator {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, JoinGameHTTPResponse{
				Success: false,
				Error:   "team cannot be combined with isSpectator",
			})
			return
		}
	}

	// Every join counts, also one with a wrong code or password, so that nobody can try them
	// without end
	client := s.limits.clientOf(r)
	if _, wait := s.limits.count(client, limitJoin); wait > 0 {
		setRetryAfter(w, wait)
		w.WriteHeader(http.StatusTooManyRequests)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   tooManyRequestsMessage,
		})
		return
	}

	// Find room by code
	room, exists := s.roomManager.GetGameRoomByCode(req.RoomCode)
	if !exists {
		if s.passOn(w, r, readBody.Bytes(), roomKeyCode, req.RoomCode) {
			return
		}
		s.reportDenied(client, deniedJoin, deniedRoomNotFound, nil)
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Add player to room. A room that is not a stepped room with teams refuses a team, and adds
	// nobody; it checks that after the password, so a wrong one tells nothing of the room
	isSpectator := req.IsSpectator
	player, err := joinWithPassword(room, req.RoomPassword, &ConnectedPlayer{Name: req.PlayerName, IsSpectator: isSpectator, IsBot: req.IsBot}, team)
	if err != nil {
		if errors.Is(err, errTeamNeedsSteppedTeams) {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, JoinGameHTTPResponse{
				Success: false,
				Error:   errTeamNeedsSteppedTeams.Error(),
			})
			return
		}
		if errors.Is(err, errRoomFull) {
			w.WriteHeader(http.StatusConflict)
			writeJSON(w, JoinGameHTTPResponse{
				Success: false,
				Error:   roomFullMessage,
			})
			return
		}
		if errors.Is(err, errWrongRoomPassword) {
			s.reportDenied(client, deniedJoin, deniedWrongPassword, room)
			w.WriteHeader(http.StatusForbidden)
			writeJSON(w, JoinGameHTTPResponse{
				Success: false,
				Error:   errWrongRoomPassword.Error(),
			})
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, JoinGameHTTPResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}
	s.siem.playerJoined(room, player.ID, isSpectator)

	// Get canvas size
	canvasSizeX, canvasSizeY := room.currentMap().GetCanvasSize()

	// update last activity for the room
	s.serverLock.Lock()
	s.recordActivityLocked(room.ID, player.IsBot)
	s.serverLock.Unlock()

	// Build response
	response := JoinGameHTTPResponse{
		Success:     true,
		PlayerID:    player.ID,
		PlayerToken: player.Token,
		RoomID:      room.ID,
		RoomCode:    room.RoomCode,
		IsSpectator: isSpectator,
		CanvasSizeX: canvasSizeX,
		CanvasSizeY: canvasSizeY,
	}

	// Include training settings in response if joining a training game
	if room.TrainingOptions != nil && room.TrainingOptions.Enabled {
		response.TrainingMode = true
		response.TickMultiplier = room.TickMultiplier
		response.MaxGameDurationSec = room.TrainingOptions.MaxGameDurationSec
		response.MaxKills = room.TrainingOptions.MaxKills
	}

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, response)

	log.Printf("Player %s joined game room %s via HTTP API", player.ID, room.ID)
}

// reportMissingToken reports a request without a player token as denied access. It comes
// before the room is looked up, so the room may not exist.
func (s *Server) reportMissingToken(r *http.Request, operation deniedOperation, roomID string) {
	room, _ := s.roomManager.GetGameRoom(roomID)
	s.reportDenied(s.limits.clientOf(r), operation, deniedMissingToken, room)
}

// reportDenied reports a refused request of a client as denied access, unless the client has
// caused too many of these events. room is that of siemEvents.accessDenied.
func (s *Server) reportDenied(client netip.Prefix, operation deniedOperation, reason deniedReason, room *GameRoom) {
	if _, wait := s.limits.count(client, limitAccess); wait == 0 {
		s.siem.accessDenied(operation, reason, room)
	}
}

// HandleGetRoomState handles HTTP requests to get the current game state for a room
func (s *Server) HandleGetRoomState(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow GET requests
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, GetRoomStateResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Extract roomId from URL path: /api/rooms/{roomId}/state
	path := r.URL.Path
	prefix := "/api/rooms/"
	suffix := "/state"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, GetRoomStateResponse{
			Success: false,
			Error:   "Invalid URL format",
		})
		return
	}
	roomID := strings.TrimSuffix(strings.TrimPrefix(path, prefix), suffix)
	if roomID == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, GetRoomStateResponse{
			Success: false,
			Error:   "Room ID is required",
		})
		return
	}

	// Get player token from query parameter or header
	playerToken := r.URL.Query().Get("playerToken")
	if playerToken == "" {
		playerToken = r.Header.Get("X-Player-Token")
	}
	if playerToken == "" {
		// Check Authorization header (Bearer token format)
		auth := r.Header.Get("Authorization")
		if strings.HasPrefix(auth, "Bearer ") {
			playerToken = strings.TrimPrefix(auth, "Bearer ")
		}
	}
	if playerToken == "" {
		s.reportMissingToken(r, deniedState, roomID)
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, GetRoomStateResponse{
			Success: false,
			Error:   "Player token is required (provide via playerToken query param, X-Player-Token header, or Authorization: Bearer header)",
		})
		return
	}

	// Get room by ID
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, GetRoomStateResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Verify player token belongs to a player in the room (thread-safe)
	viewer := room.playerByToken(playerToken)
	if viewer == nil {
		s.reportDenied(s.limits.clientOf(r), deniedState, deniedInvalidToken, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, GetRoomStateResponse{
			Success: false,
			Error:   "Player token is not authorized for this room",
		})
		return
	}

	// Get the game state as this player may see it
	objectStates, simTimeMs := room.getTimedObjectStatesFor(viewer)

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, GetRoomStateResponse{
		Success:      true,
		RoomID:       room.ID,
		Timestamp:    time.Now().UTC().Format(time.RFC3339),
		SimTimeMs:    &simTimeMs,
		ObjectStates: objectStates,
	})
}

// HandleResetGame handles HTTP requests to reset a game room for a new training episode
func (s *Server) HandleResetGame(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow POST requests
	if r.Method != "POST" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Extract roomId from URL path: /api/rooms/{roomId}/reset
	path := r.URL.Path
	prefix := "/api/rooms/"
	suffix := "/reset"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "Invalid URL format",
		})
		return
	}
	roomID := strings.TrimSuffix(strings.TrimPrefix(path, prefix), suffix)
	if roomID == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "Room ID is required",
		})
		return
	}

	// Get player token from header for authentication
	playerToken := r.Header.Get("X-Player-Token")
	if playerToken == "" {
		// Check Authorization header (Bearer token format)
		auth := r.Header.Get("Authorization")
		if strings.HasPrefix(auth, "Bearer ") {
			playerToken = strings.TrimPrefix(auth, "Bearer ")
		}
	}
	if playerToken == "" {
		s.reportMissingToken(r, deniedReset, roomID)
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)",
		})
		return
	}

	// Get room by ID
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Verify player token belongs to a player in the room (thread-safe)
	if !room.IsPlayerTokenValid(playerToken) {
		s.reportDenied(s.limits.clientOf(r), deniedReset, deniedInvalidToken, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "Player token is not authorized for this room",
		})
		return
	}

	// A stepped room is reset only through the training step endpoint
	if room.IsStepped() {
		w.WriteHeader(http.StatusConflict)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   errSteppedRoomInput,
		})
		return
	}

	// Any player may ask for a reset, and in a match it would undo a lost round. The game master
	// may switch the room's mode at any time, so the reset checks it again in its own hold
	if room.IsMatchRoom() {
		w.WriteHeader(http.StatusConflict)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   "a room with rounds cannot be reset",
		})
		return
	}

	// Parse optional request body for room password validation
	var req ResetGameHTTPRequest
	if r.Body != nil && r.ContentLength > 0 {
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, ResetGameHTTPResponse{
				Success: false,
				Error:   "Invalid request format",
			})
			return
		}

		// Validate room password if provided
		if req.RoomPassword != "" && room.Password != strings.ToUpper(req.RoomPassword) {
			s.reportDenied(s.limits.clientOf(r), deniedReset, deniedWrongPassword, room)
			w.WriteHeader(http.StatusForbidden)
			writeJSON(w, ResetGameHTTPResponse{
				Success: false,
				Error:   "Invalid room password",
			})
			return
		}
	}

	// Reset the game room
	if err := room.resetFreePlay(); err != nil {
		w.WriteHeader(http.StatusConflict)
		writeJSON(w, ResetGameHTTPResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}

	// Update room activity
	s.serverLock.Lock()
	s.lastActivity[roomID] = time.Now()
	s.serverLock.Unlock()

	// Queue a full game state update to broadcast to all connected WebSocket clients
	s.gameStateUpdateQueue <- GameUpdateQueueItem{
		RoomID: roomID,
		Update: &types.GameUpdate{FullUpdate: true},
	}

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, ResetGameHTTPResponse{
		Success: true,
	})

	log.Printf("Game room %s reset via HTTP API", roomID) //nolint:gosec // G706: roomID matched an existing room above
}

// HandleGetRoomStats handles HTTP requests to get player statistics for a room
func (s *Server) HandleGetRoomStats(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow GET requests
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, GetRoomStatsHTTPResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Extract roomId from URL path: /api/rooms/{roomId}/stats
	path := r.URL.Path
	prefix := "/api/rooms/"
	suffix := "/stats"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, GetRoomStatsHTTPResponse{
			Success: false,
			Error:   "Invalid URL format",
		})
		return
	}
	roomID := strings.TrimSuffix(strings.TrimPrefix(path, prefix), suffix)
	if roomID == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, GetRoomStatsHTTPResponse{
			Success: false,
			Error:   "Room ID is required",
		})
		return
	}

	// Get player token from query parameter or header
	playerToken := r.URL.Query().Get("playerToken")
	if playerToken == "" {
		playerToken = r.Header.Get("X-Player-Token")
	}
	if playerToken == "" {
		// Check Authorization header (Bearer token format)
		auth := r.Header.Get("Authorization")
		if strings.HasPrefix(auth, "Bearer ") {
			playerToken = strings.TrimPrefix(auth, "Bearer ")
		}
	}
	if playerToken == "" {
		s.reportMissingToken(r, deniedStats, roomID)
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, GetRoomStatsHTTPResponse{
			Success: false,
			Error:   "Player token is required (provide via playerToken query param, X-Player-Token header, or Authorization: Bearer header)",
		})
		return
	}

	// Get room by ID
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, GetRoomStatsHTTPResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Verify player token belongs to a player in the room (thread-safe)
	if !room.IsPlayerTokenValid(playerToken) {
		s.reportDenied(s.limits.clientOf(r), deniedStats, deniedInvalidToken, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, GetRoomStatsHTTPResponse{
			Success: false,
			Error:   "Player token is not authorized for this room",
		})
		return
	}

	// Get player stats with names atomically
	stats := room.GetAllPlayerStatsWithNames()
	playerStatsDTO := make(map[string]*PlayerStatsDTO, len(stats))
	for playerID, stat := range stats {
		playerStatsDTO[playerID] = &PlayerStatsDTO{
			PlayerID:   stat.PlayerID,
			PlayerName: stat.PlayerName,
			Kills:      stat.Kills,
			Deaths:     stat.Deaths,
		}
	}

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, GetRoomStatsHTTPResponse{
		Success:     true,
		RoomID:      room.ID,
		PlayerStats: playerStatsDTO,
	})
}

// extractBotActionPathParams extracts roomId and playerId from the URL path
// Expected format: /api/rooms/{roomId}/players/{playerId}/action
func extractBotActionPathParams(path string) (roomID string, playerID string, ok bool) {
	parts := strings.Split(path, "/")
	// parts = ["", "api", "rooms", "{roomId}", "players", "{playerId}", "action"]
	if len(parts) == 7 && parts[1] == "api" && parts[2] == "rooms" &&
		parts[4] == "players" && parts[6] == "action" {
		return parts[3], parts[5], true
	}
	return "", "", false
}

// extractAddBotPathParams extracts roomId from /api/rooms/{roomId}/bots
func extractAddBotPathParams(path string) (roomID string, ok bool) {
	prefix := "/api/rooms/"
	suffix := "/bots"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		return "", false
	}
	roomID = strings.TrimSuffix(strings.TrimPrefix(path, prefix), suffix)
	return roomID, roomID != ""
}

// extractRemoveBotPathParams extracts roomId and botId from /api/rooms/{roomId}/bots/{botId}
func extractRemoveBotPathParams(path string) (roomID string, botID string, ok bool) {
	parts := strings.Split(path, "/")
	// parts = ["", "api", "rooms", "{roomId}", "bots", "{botId}"]
	if len(parts) == 6 && parts[1] == "api" && parts[2] == "rooms" && parts[4] == "bots" {
		return parts[3], parts[5], parts[3] != "" && parts[5] != ""
	}
	return "", "", false
}

// HandleBotAction handles HTTP requests to submit bot actions
func (s *Server) HandleBotAction(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow POST requests
	if r.Method != "POST" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Extract roomId and playerId from URL path
	roomID, playerID, ok := extractBotActionPathParams(r.URL.Path)
	if !ok {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Invalid URL format. Expected: /api/rooms/{roomId}/players/{playerId}/action",
		})
		return
	}

	// Get player token from X-Player-Token header or Authorization header (Bearer token format)
	playerToken := r.Header.Get("X-Player-Token")
	if playerToken == "" {
		auth := r.Header.Get("Authorization")
		if strings.HasPrefix(auth, "Bearer ") {
			playerToken = strings.TrimPrefix(auth, "Bearer ")
		}
	}
	if playerToken == "" {
		s.reportMissingToken(r, deniedAction, roomID)
		log.Printf("HandleBotAction: Missing player token for room %q, player %q", roomID, playerID) //nolint:gosec // G706: %q escapes control characters in the path values
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)",
		})
		return
	}

	// Get room by ID
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Get player by ID
	player, exists := room.GetPlayer(playerID)
	if !exists {
		s.reportDenied(s.limits.clientOf(r), deniedAction, deniedPlayerNotFound, room)
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Player not found",
		})
		return
	}

	// Validate player token
	if player.Token != playerToken {
		s.reportDenied(s.limits.clientOf(r), deniedAction, deniedInvalidToken, room)
		log.Printf("HandleBotAction: Invalid player token for room %s, player %s", roomID, playerID) //nolint:gosec // G706: roomID and playerID matched an existing room and player above
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Invalid player token",
		})
		return
	}

	// A stepped room takes input only through the training step endpoint
	if room.IsStepped() {
		w.WriteHeader(http.StatusConflict)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   errSteppedRoomInput,
		})
		return
	}

	// Parse request body (limit to 1MB to prevent abuse)
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
	var req types.BotActionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, types.BotActionResponse{
			Success: false,
			Error:   "Invalid request format",
		})
		return
	}

	// Process each action
	actionsProcessed := 0
	for _, action := range req.Actions {
		event, err := botActionEvent(roomID, playerID, action)
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, types.BotActionResponse{
				Success: false,
				Error:   err.Error(),
			})
			return
		}

		// Process the event (reuses processEvent from message_handlers.go)
		s.processEvent(room, event)
		actionsProcessed++
	}

	// Update room activity
	s.serverLock.Lock()
	s.recordActivityLocked(roomID, player.IsBot)
	s.serverLock.Unlock()

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, types.BotActionResponse{
		Success:          true,
		ActionsProcessed: actionsProcessed,
		Timestamp:        time.Now().UnixMilli(),
	})

	log.Printf("Bot action submitted for player %s in room %s: %d actions processed", playerID, roomID, actionsProcessed) //nolint:gosec // G706: roomID and playerID matched an existing room and player above
}

// botActionEvent builds the input event for one bot action of a player, or returns
// an error that describes why the action is invalid.
func botActionEvent(roomID string, playerID string, action types.BotAction) (*game_objects.GameEvent, error) {
	switch action.Type {
	case "key":
		// Validate key value
		key := strings.ToUpper(action.Key)
		if key != "W" && key != "A" && key != "S" && key != "D" && key != "SPACE" {
			return nil, errors.New("Invalid key value. Must be W, A, S, D, or SPACE") //nolint:staticcheck // ST1005: the text is the bot action API's error message
		}
		eventData := map[string]interface{}{
			"playerId": playerID,
			"key":      key,
			"isDown":   action.IsDown,
		}
		return game_objects.NewGameEvent(roomID, game_objects.EventPlayerKeyInput, eventData, 1, nil), nil

	case "click":
		eventData := map[string]interface{}{
			"playerId": playerID,
			"x":        action.X,
			"y":        action.Y,
			"isDown":   action.IsDown,
			"button":   action.Button,
		}
		return game_objects.NewGameEvent(roomID, game_objects.EventPlayerClickInput, eventData, 1, nil), nil

	case "direction":
		eventData := map[string]interface{}{
			"playerId":  playerID,
			"direction": action.Direction,
		}
		return game_objects.NewGameEvent(roomID, game_objects.EventPlayerDirection, eventData, 1, nil), nil

	default:
		return nil, fmt.Errorf("Invalid action type: %s. Must be key, click, or direction", action.Type) //nolint:staticcheck // ST1005: the text is the bot action API's error message, unchanged
	}
}

// Limits of the training step endpoint
const (
	// MinTicksPerStep and MaxTicksPerStep bound a request's ticksPerStep
	MinTicksPerStep = 1
	MaxTicksPerStep = 50
	// MaxTrainingStepRooms is the most rooms one request may step
	MaxTrainingStepRooms = 256
	// MaxTrainingStepActionsPerPlayer is the most actions one player may send in one step
	MaxTrainingStepActionsPerPlayer = 16
	// maxTrainingStepBodyBytes caps the request body, as HandleBotAction caps its own
	maxTrainingStepBodyBytes = 1 << 20
)

// Error codes of a room entry in a training step response
const (
	TrainingStepErrorNotFound  = "not_found"
	TrainingStepErrorForbidden = "forbidden"
	TrainingStepErrorInvalid   = "invalid"
)

// HandleTrainingStep handles POST /api/training/step: for each listed stepped room it
// applies the given inputs, advances the room ticksPerStep ticks of sim time (or
// resets it), and returns its state and stats, or closes the room. Rooms share nothing, so they
// are stepped, and their results encoded, at the same time; the response lists them in request
// order. It is a training-only API: it sends no CORS headers and is registered only when the
// training step API is enabled.
func (s *Server) HandleTrainingStep(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, TrainingStepResponse{Success: false, Error: "Method not allowed"})
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxTrainingStepBodyBytes)
	var req TrainingStepRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		message := "Invalid request format"
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			message = fmt.Sprintf("request body exceeds %d bytes", tooLarge.Limit)
		}
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, TrainingStepResponse{Success: false, Error: message})
		return
	}
	if err := validateTrainingStepRequest(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, TrainingStepResponse{Success: false, Error: err.Error()})
		return
	}

	results := make([]TrainingStepRoomResult, len(req.Rooms))
	encoded := make([][]byte, len(req.Rooms))
	encodeErrors := make([]error, len(req.Rooms))
	var stepping sync.WaitGroup
	for i, entry := range req.Rooms {
		stepping.Go(func() {
			results[i] = s.stepRoom(entry, req.TicksPerStep)
			encoded[i], encodeErrors[i] = json.Marshal(results[i])
		})
	}
	stepping.Wait()

	steppedRoomIDs := make([]string, 0, len(req.Rooms))
	for i, entry := range req.Rooms {
		if results[i].ErrorCode == "" && !entry.Close {
			steppedRoomIDs = append(steppedRoomIDs, entry.RoomID)
		}
	}

	// A step is room activity: it keeps the room from being cleaned up as inactive
	if len(steppedRoomIDs) > 0 {
		now := time.Now()
		s.serverLock.Lock()
		for _, roomID := range steppedRoomIDs {
			s.lastActivity[roomID] = now
		}
		s.serverLock.Unlock()
	}

	// The results are encoded before the status is written, so that a state that cannot
	// be encoded yields an error response rather than a 200 with an empty body
	if err := errors.Join(encodeErrors...); err != nil {
		// The per-room results are lost, so name the rooms at fault, which the
		// client can reset or drop, and the rooms that were not advanced
		var unencodable, notAdvanced []string
		for i, result := range results {
			if result.ErrorCode != "" {
				notAdvanced = append(notAdvanced, result.RoomID)
			} else if encodeErrors[i] != nil {
				unencodable = append(unencodable, result.RoomID)
			}
		}
		log.Printf("HandleTrainingStep: failed to encode the state of rooms %v: %v", unencodable, err)
		message := fmt.Sprintf("failed to encode the state of rooms [%s]; the other rooms were stepped", strings.Join(unencodable, ", "))
		if len(notAdvanced) > 0 {
			message += fmt.Sprintf(", except rooms [%s], whose entries failed validation and were not advanced", strings.Join(notAdvanced, ", "))
		}
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, TrainingStepResponse{Success: false, Error: message})
		return
	}
	w.WriteHeader(http.StatusOK)
	body := slices.Concat([]byte(`{"success":true,"rooms":[`), bytes.Join(encoded, []byte(",")), []byte("]}"))
	if _, err := w.Write(body); err != nil {
		log.Printf("HandleTrainingStep: failed to write response: %v", err)
	}
}

// validateTrainingStepRequest checks the request-level limits of a training step.
func validateTrainingStepRequest(req *TrainingStepRequest) error {
	if req.TicksPerStep < MinTicksPerStep || req.TicksPerStep > MaxTicksPerStep {
		return fmt.Errorf("ticksPerStep must be between %d and %d", MinTicksPerStep, MaxTicksPerStep)
	}
	if len(req.Rooms) == 0 {
		return errors.New("rooms must list at least one room")
	}
	if len(req.Rooms) > MaxTrainingStepRooms {
		return fmt.Errorf("rooms must list at most %d rooms", MaxTrainingStepRooms)
	}
	seen := make(map[string]bool, len(req.Rooms))
	for _, entry := range req.Rooms {
		if seen[entry.RoomID] {
			return fmt.Errorf("room %q is listed more than once", entry.RoomID)
		}
		seen[entry.RoomID] = true
	}
	return nil
}

// stepRoom validates one room entry and, when it is valid, applies it to the room:
// a close, a reset, or the entry's actions followed by ticks ticks of sim time. A room that
// fails validation is left untouched.
func (s *Server) stepRoom(entry TrainingStepRoomRequest, ticks int) TrainingStepRoomResult {
	fail := func(code string, message string) TrainingStepRoomResult {
		return TrainingStepRoomResult{RoomID: entry.RoomID, ErrorCode: code, Error: message}
	}

	room, exists := s.roomManager.GetGameRoom(entry.RoomID)
	if !exists {
		return fail(TrainingStepErrorNotFound, "room not found")
	}

	// Hold the room's step lock from validation to the response, so that two
	// requests naming the same room take turns
	room.stepLock.Lock()
	defer room.stepLock.Unlock()

	// Only the room's client, which plays every seat, may step it: a step result holds the true
	// states of cloaked players
	if !room.isCreatorToken(entry.PlayerToken) {
		return fail(TrainingStepErrorForbidden, "player token is not that of the player who created this room")
	}
	if !room.IsStepped() {
		return fail(TrainingStepErrorInvalid, "room is not a stepped room")
	}
	if entry.Close && (entry.Reset || entry.Seed != nil || len(entry.Actions) > 0) {
		return fail(TrainingStepErrorInvalid, "a close entry must not carry reset, seed or actions")
	}
	if entry.Reset && len(entry.Actions) > 0 {
		return fail(TrainingStepErrorInvalid, "a reset entry must not carry actions")
	}
	if !entry.Reset && entry.Seed != nil {
		return fail(TrainingStepErrorInvalid, "seed is allowed only with reset")
	}

	if entry.Close {
		if !s.closeSteppedRoom(room) {
			return fail(TrainingStepErrorNotFound, "room not found")
		}
		return TrainingStepRoomResult{RoomID: room.ID}
	}

	if entry.Reset {
		room.reset(entry.Seed)
		return steppedRoomResult(room, allObjects)
	}

	// Build every event before applying any, so that an invalid action leaves the
	// room untouched. Players' actions are applied in the order the players joined.
	for playerID, actions := range entry.Actions {
		if !room.isActivePlayer(playerID) {
			return fail(TrainingStepErrorInvalid, fmt.Sprintf("actions name %q, which is not a player of this room", playerID))
		}
		if len(actions) > MaxTrainingStepActionsPerPlayer {
			return fail(TrainingStepErrorInvalid, fmt.Sprintf("player %q has %d actions; at most %d are allowed per step", playerID, len(actions), MaxTrainingStepActionsPerPlayer))
		}
	}
	var events []*game_objects.GameEvent
	for _, playerID := range room.ObjectManager.GetPlayerIDs() {
		for _, action := range entry.Actions[playerID] {
			event, err := botActionEvent(room.ID, playerID, action)
			if err != nil {
				return fail(TrainingStepErrorInvalid, fmt.Sprintf("player %q: %v", playerID, err))
			}
			events = append(events, event)
		}
	}

	for _, event := range events {
		applyEvent(room, event)
	}
	for range ticks {
		stepTick(room)
	}
	return steppedRoomResult(room, changingObjects)
}

// closeSteppedRoom removes a stepped room that its client is done with, which frees its
// place under MaxSteppedRooms. It reports whether the room was still there.
func (s *Server) closeSteppedRoom(room *GameRoom) bool {
	if !s.roomManager.RemoveGameRoom(room.ID) {
		return false
	}
	s.serverLock.Lock()
	s.forgetRoomLocked(room.ID)
	s.serverLock.Unlock()
	s.siem.roomRemoved(room, removedClosed)
	return true
}

// stepTick advances a stepped room by one tick. Its clock moves with the simulation
// lock held too, so that nobody reads the room at a time it has not been ticked to.
func stepTick(room *GameRoom) {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	room.stepClock.Advance(DefaultTickInterval)
	applyEventLocked(room, game_objects.NewGameEvent(room.ID, game_objects.EventGameTick, nil, 1, nil))
}

// steppedRoomResult builds the response entry of a room that was stepped, with the states of the
// objects given: every object after a reset, and those that can change otherwise.
func steppedRoomResult(room *GameRoom, objects stepObjects) TrainingStepRoomResult {
	simTimeMs := room.SimTimeMs()
	state := room.getSteppedState(objects)
	return TrainingStepRoomResult{
		RoomID:       room.ID,
		SimTimeMs:    &simTimeMs,
		ObjectStates: state.objectStates,
		RoomEffects:  state.roomEffects,
		Lava:         state.lava,
		Cloaked:      state.cloaked,
		PlayerStats:  room.GetAllPlayerStats(),
	}
}

// HandleGetTrainingSessions handles HTTP requests to list active training sessions
func (s *Server) HandleGetTrainingSessions(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow GET requests
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, map[string]interface{}{
			"error": "Method not allowed",
		})
		return
	}

	// Get all training rooms
	trainingRooms := s.roomManager.GetTrainingRooms()

	// Build response
	sessions := make([]TrainingSessionInfo, 0, len(trainingRooms))
	for _, room := range trainingRooms {
		// Format duration as a human-readable string
		duration := room.GetRoomDuration()
		durationStr := duration.Round(time.Second).String()

		sessions = append(sessions, TrainingSessionInfo{
			RoomID:         room.ID,
			RoomCode:       room.RoomCode,
			TickMultiplier: room.TickMultiplier,
			PlayerCount:    room.GetPlayerCount(),
			SpectatorCount: room.GetSpectatorCount(),
			Duration:       durationStr,
		})
	}

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, GetTrainingSessionsResponse{
		Sessions: sessions,
	})
}

// HandleHealth handles HTTP requests for server health checks
func (s *Server) HandleHealth(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow GET requests
	if r.Method != "GET" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, map[string]interface{}{
			"error": "Method not allowed",
		})
		return
	}

	// Return success response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, HealthCheckResponse{
		Status:    "ok",
		Timestamp: time.Now().UTC().Format(time.RFC3339),
	})
}

// getBotServiceURL returns the Bot Service URL from environment or default
func getBotServiceURL() string {
	url := os.Getenv("BOT_SERVICE_URL")
	if url == "" {
		return "http://localhost:8080"
	}
	return url
}

// botServiceClient is a reusable HTTP client for Bot Service requests
// This enables connection pooling and HTTP keep-alive
var botServiceClient = &http.Client{Timeout: 10 * time.Second}

// HandleAddBot handles POST /api/rooms/{roomId}/bots
func (s *Server) HandleAddBot(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	// The path also takes GET, see HandleListBots
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow POST requests
	if r.Method != "POST" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Extract roomId from URL path: /api/rooms/{roomId}/bots
	roomID, ok := extractAddBotPathParams(r.URL.Path)
	if !ok {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Invalid URL format. Expected: /api/rooms/{roomId}/bots",
		})
		return
	}

	if roomID == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Room ID is required",
		})
		return
	}

	playerToken := playerTokenFromHeaders(r)
	if playerToken == "" {
		s.reportMissingToken(r, deniedAddBot, roomID)
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)",
		})
		return
	}

	// Get room by ID
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Verify player token belongs to a player in the room, and only the game master manages bots
	player, isGameMaster := room.gameMasterByToken(playerToken)
	if player == nil {
		s.reportDenied(s.limits.clientOf(r), deniedAddBot, deniedInvalidToken, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Player token is not authorized for this room",
		})
		return
	}
	if !isGameMaster {
		s.reportDenied(s.limits.clientOf(r), deniedAddBot, deniedNotGameMaster, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   notGameMasterMessage,
		})
		return
	}

	// Parse request body (limit to 1MB to prevent abuse)
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
	var req AddBotRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Invalid request format",
		})
		return
	}

	if err := validateAddBotRequest(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   err.Error(),
		})
		return
	}

	// The bot's own join checks this too, as it does the name
	if room.isFull() {
		w.WriteHeader(http.StatusConflict)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   roomFullMessage,
		})
		return
	}

	// Set default player name if not provided
	playerName := req.PlayerName
	if playerName == "" {
		playerName = "Bot"
	}

	// Construct Bot Service request
	botServiceReq := botServiceSpawnRequest{
		RoomCode:     room.RoomCode,
		RoomPassword: room.Password,
		BotConfig: botServiceBotConfig{
			Difficulty: req.Difficulty,
			BotType:    req.BotType,
			ModelID:    req.ModelID,
			Generation: req.Generation,
			PlayerName: playerName,
		},
	}

	// Marshal request body
	reqBody, err := json.Marshal(botServiceReq)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Failed to construct request",
		})
		return
	}

	// Forward request to Bot Service (using request context for cancellation propagation)
	botServiceURL := getBotServiceURL()
	proxyReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, botServiceURL+"/bots/spawn", bytes.NewReader(reqBody))
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Failed to construct request",
		})
		return
	}
	proxyReq.Header.Set("Content-Type", "application/json")
	// The Bot Service sends this along with the bot's join, which then counts for the client
	// that added the bot
	s.limits.setClient(proxyReq.Header, s.limits.clientOf(r))

	resp, err := botServiceClient.Do(proxyReq)
	if err != nil {
		log.Printf("HandleAddBot: Failed to connect to Bot Service: %v", err)
		w.WriteHeader(http.StatusServiceUnavailable)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Bot Service unavailable",
		})
		return
	}
	defer func() { _ = resp.Body.Close() }()

	// Read response body (limit to 1MB to prevent memory exhaustion)
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Failed to read Bot Service response",
		})
		return
	}

	if !json.Valid(respBody) {
		log.Printf("HandleAddBot: Bot Service returned status %d and no JSON", resp.StatusCode)
		w.WriteHeader(http.StatusBadGateway)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   "Failed to parse Bot Service response",
		})
		return
	}

	// Return why the Bot Service refused, so that the caller learns it. Fields of another type
	// than expected, as in an answer that is not from the service's own code, stay empty
	var botServiceResp botServiceSpawnResponse
	_ = json.Unmarshal(respBody, &botServiceResp)
	if resp.StatusCode >= 400 || !botServiceResp.Success {
		log.Printf("HandleAddBot: Bot Service returned status %d", resp.StatusCode)
		status := resp.StatusCode
		if status < 400 {
			status = http.StatusBadGateway
		}
		if retryAfter := resp.Header.Get("Retry-After"); retryAfter != "" {
			w.Header().Set("Retry-After", retryAfter)
		}
		w.WriteHeader(status)
		writeJSON(w, AddBotResponse{
			Success: false,
			Error:   cmp.Or(botServiceResp.Error, fmt.Sprintf("Bot Service error (status %d)", resp.StatusCode)),
		})
		return
	}

	// Adding a bot is activity of the room, though what the bot does is not
	s.serverLock.Lock()
	s.lastActivity[roomID] = time.Now()
	s.serverLock.Unlock()

	// Return response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, AddBotResponse(botServiceResp))
	log.Printf("Bot %q added to room %s via HTTP API", botServiceResp.BotID, roomID) //nolint:gosec // G706: roomID matched an existing room above; %q escapes the Bot Service's bot ID
}

// HandleRemoveBot handles DELETE /api/rooms/{roomId}/bots/{botId}
func (s *Server) HandleRemoveBot(w http.ResponseWriter, r *http.Request) {
	// Set response headers
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "DELETE, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	// Handle preflight requests
	if r.Method == "OPTIONS" {
		w.WriteHeader(http.StatusOK)
		return
	}

	// Only allow DELETE requests
	if r.Method != "DELETE" {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Method not allowed",
		})
		return
	}

	// Extract roomId and botId from URL path: /api/rooms/{roomId}/bots/{botId}
	roomID, botID, ok := extractRemoveBotPathParams(r.URL.Path)
	if !ok {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Invalid URL format. Expected: /api/rooms/{roomId}/bots/{botId}",
		})
		return
	}

	if roomID == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Room ID is required",
		})
		return
	}

	if botID == "" {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Bot ID is required",
		})
		return
	}

	playerToken := playerTokenFromHeaders(r)
	if playerToken == "" {
		s.reportMissingToken(r, deniedRemoveBot, roomID)
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)",
		})
		return
	}

	// Get room by ID
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Room not found",
		})
		return
	}

	// Verify player token belongs to a player in the room, and only the game master manages bots
	player, isGameMaster := room.gameMasterByToken(playerToken)
	if player == nil {
		s.reportDenied(s.limits.clientOf(r), deniedRemoveBot, deniedInvalidToken, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Player token is not authorized for this room",
		})
		return
	}
	if !isGameMaster {
		s.reportDenied(s.limits.clientOf(r), deniedRemoveBot, deniedNotGameMaster, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   notGameMasterMessage,
		})
		return
	}

	// Forward DELETE request to Bot Service (using request context for cancellation propagation).
	// With the room's code it removes only a bot of this room, and answers 404 for another's
	botServiceURL := getBotServiceURL()
	target := botServiceURL + "/bots/" + url.PathEscape(botID) + "?" + url.Values{"room_code": {room.RoomCode}}.Encode()
	proxyReq, err := http.NewRequestWithContext(r.Context(), http.MethodDelete, target, nil) //nolint:gosec // G704: host is fixed by BOT_SERVICE_URL; botID is path-escaped and the query encoded
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Failed to construct request",
		})
		return
	}

	resp, err := botServiceClient.Do(proxyReq) //nolint:gosec // G704: request built above against the fixed BOT_SERVICE_URL host
	if err != nil {
		log.Printf("HandleRemoveBot: Failed to connect to Bot Service: %v", err)
		w.WriteHeader(http.StatusServiceUnavailable)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Bot Service unavailable",
		})
		return
	}
	defer func() { _ = resp.Body.Close() }()

	// Read response body (limit to 1MB to prevent memory exhaustion)
	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Failed to read Bot Service response",
		})
		return
	}

	// Handle Bot Service 404 (bot not found)
	if resp.StatusCode == http.StatusNotFound {
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Bot not found",
		})
		return
	}

	// Handle other non-success status codes from Bot Service
	if resp.StatusCode >= 400 {
		log.Printf("HandleRemoveBot: Bot Service returned status %d", resp.StatusCode)
		w.WriteHeader(resp.StatusCode)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   fmt.Sprintf("Bot Service error (status %d)", resp.StatusCode),
		})
		return
	}

	// Parse Bot Service response
	var botServiceResp botServiceRemoveResponse
	if err := json.Unmarshal(respBody, &botServiceResp); err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		writeJSON(w, RemoveBotResponse{
			Success: false,
			Error:   "Failed to parse Bot Service response",
		})
		return
	}

	// Update room activity
	s.serverLock.Lock()
	s.lastActivity[roomID] = time.Now()
	s.serverLock.Unlock()

	// Return response
	w.WriteHeader(http.StatusOK)
	writeJSON(w, RemoveBotResponse(botServiceResp))

	if botServiceResp.Success {
		log.Printf("Bot %q removed from room %s via HTTP API", botID, roomID) //nolint:gosec // G706: roomID matched an existing room above; %q escapes botID
	}
}
