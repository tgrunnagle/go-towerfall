package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// botServiceUnavailableMessage is the error in the response to a request that needs the Bot
// Service when it cannot be reached.
const botServiceUnavailableMessage = "Bot Service unavailable"

// ListBotsResponse is the response to GET /api/rooms/{roomId}/bots that succeeded. A refused
// one is a botErrorResponse.
type ListBotsResponse struct {
	Success bool `json:"success"`
	// Bots are the bots of the room, in the order they were added
	Bots []BotSummary `json:"bots"`
}

// botErrorResponse is the response to a request about bots that failed.
type botErrorResponse struct {
	Success bool   `json:"success"`
	Error   string `json:"error"`
}

// BotSummary is what a player of a room learns of one of its bots.
type BotSummary struct {
	BotID      string `json:"botId"`
	PlayerName string `json:"playerName"`
}

// GetBotModelsResponse is the response to GET /api/botModels.
type GetBotModelsResponse struct {
	Models []BotModel `json:"models"`
}

// BotModel is what a client learns of a model that neural network bots can play.
type BotModel struct {
	ModelID    string `json:"modelId"`
	Generation int    `json:"generation"`
}

// botServiceBotInfo is the part of a bot in the Bot Service's GET /bots that the server reads.
type botServiceBotInfo struct {
	BotID      string `json:"bot_id"`
	PlayerName string `json:"player_name"`
	RoomCode   string `json:"room_code"`
}

// botServiceModel is the part of a model in the Bot Service's GET /bots/models that the server
// reads.
type botServiceModel struct {
	ModelID    string `json:"model_id"`
	Generation int    `json:"generation"`
}

// botServiceError is a failed request to the Bot Service: the status and error for the
// response to the client.
type botServiceError struct {
	status  int
	message string
}

// getFromBotService sends a GET for path and query to the Bot Service and decodes its JSON
// answer into v. It returns the error to answer with if the service cannot be reached, refuses,
// or answers with something else than JSON of v's shape.
func getFromBotService(ctx context.Context, path string, query url.Values, v any) *botServiceError {
	target := getBotServiceURL() + path
	if len(query) > 0 {
		target += "?" + query.Encode()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return &botServiceError{http.StatusInternalServerError, "Failed to construct request"}
	}
	resp, err := botServiceClient.Do(req) //nolint:gosec // G704: the host is fixed by BOT_SERVICE_URL; path and query are built by the server
	if err != nil {
		log.Printf("GET %s: Failed to connect to Bot Service: %v", path, err)
		return &botServiceError{http.StatusServiceUnavailable, botServiceUnavailableMessage}
	}
	defer func() { _ = resp.Body.Close() }()

	// Limit to 1MB to prevent memory exhaustion
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return &botServiceError{http.StatusBadGateway, "Failed to read Bot Service response"}
	}
	if resp.StatusCode >= 400 {
		log.Printf("GET %s: Bot Service returned status %d", path, resp.StatusCode)
		return &botServiceError{http.StatusBadGateway, fmt.Sprintf("Bot Service error (status %d)", resp.StatusCode)}
	}
	if err := json.Unmarshal(body, v); err != nil {
		log.Printf("GET %s: Bot Service response does not parse: %v", path, err)
		return &botServiceError{http.StatusBadGateway, "Failed to parse Bot Service response"}
	}
	return nil
}

// playerTokenFromHeaders returns the player token of a request from its X-Player-Token header,
// or else from an Authorization: Bearer header, or "" without one.
func playerTokenFromHeaders(r *http.Request) string {
	if token := r.Header.Get("X-Player-Token"); token != "" {
		return token
	}
	auth := r.Header.Get("Authorization")
	if strings.HasPrefix(auth, "Bearer ") {
		return strings.TrimPrefix(auth, "Bearer ")
	}
	return ""
}

// HandleListBots handles GET /api/rooms/{roomId}/bots: the bots of a room, for any player or
// spectator of it.
func (s *Server) HandleListBots(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	// The path also takes POST, see HandleAddBot
	w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")

	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodGet {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, botErrorResponse{Error: "Method not allowed"})
		return
	}

	roomID, ok := extractAddBotPathParams(r.URL.Path)
	if !ok {
		w.WriteHeader(http.StatusBadRequest)
		writeJSON(w, botErrorResponse{Error: "Invalid URL format. Expected: /api/rooms/{roomId}/bots"})
		return
	}

	playerToken := playerTokenFromHeaders(r)
	if playerToken == "" {
		s.reportMissingToken(r, deniedListBots, roomID)
		w.WriteHeader(http.StatusUnauthorized)
		writeJSON(w, botErrorResponse{Error: "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)"})
		return
	}

	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
		w.WriteHeader(http.StatusNotFound)
		writeJSON(w, botErrorResponse{Error: "Room not found"})
		return
	}

	// Any player or spectator of the room may see its bots
	if room.playerByToken(playerToken) == nil {
		s.reportDenied(s.limits.clientOf(r), deniedListBots, deniedInvalidToken, room)
		w.WriteHeader(http.StatusForbidden)
		writeJSON(w, botErrorResponse{Error: "Player token is not authorized for this room"})
		return
	}

	var bots []botServiceBotInfo
	if failed := getFromBotService(r.Context(), "/bots", url.Values{"room_code": {room.RoomCode}}, &bots); failed != nil {
		w.WriteHeader(failed.status)
		writeJSON(w, botErrorResponse{Error: failed.message})
		return
	}

	// The Bot Service lists only the room's bots, as asked. Checking again keeps the bots of
	// other rooms out also if it did not
	summaries := make([]BotSummary, 0, len(bots))
	for _, bot := range bots {
		if strings.EqualFold(bot.RoomCode, room.RoomCode) {
			summaries = append(summaries, BotSummary{BotID: bot.BotID, PlayerName: bot.PlayerName})
		}
	}
	w.WriteHeader(http.StatusOK)
	writeJSON(w, ListBotsResponse{Success: true, Bots: summaries})
}

// HandleGetBotModels handles GET /api/botModels: the models that neural network bots can play,
// for anyone, as GET /api/items.
func (s *Server) HandleGetBotModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", "GET, OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodGet {
		w.WriteHeader(http.StatusMethodNotAllowed)
		writeJSON(w, map[string]string{"error": "Method not allowed"})
		return
	}

	models, failed := s.botModels.get(r.Context())
	if failed != nil {
		w.WriteHeader(failed.status)
		writeJSON(w, map[string]string{"error": failed.message})
		return
	}
	w.WriteHeader(http.StatusOK)
	writeJSON(w, GetBotModelsResponse{Models: models})
}

// botModelsCacheTTL is how long the server answers GET /api/botModels from the Bot Service's last
// answer. The endpoint needs no token, and the Bot Service, which also runs the live bots, loads
// its models only when it starts.
const botModelsCacheTTL = 30 * time.Second

// botModelsCache holds the Bot Service's last list of models. The zero value is ready for use.
type botModelsCache struct {
	// mu is held during a request to the Bot Service too, so requests that come together send
	// one
	mu        sync.Mutex
	models    []BotModel
	fetchedAt time.Time
	// now is the clock, time.Now when nil. Tests set their own
	now func() time.Time
}

// get returns the models, from the cache if they were fetched within botModelsCacheTTL, or else
// from the Bot Service. A failure is not cached.
func (c *botModelsCache) get(ctx context.Context) ([]BotModel, *botServiceError) {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := time.Now
	if c.now != nil {
		now = c.now
	}
	if c.models != nil && now().Sub(c.fetchedAt) < botModelsCacheTTL {
		return c.models, nil
	}

	var answer []botServiceModel
	if failed := getFromBotService(ctx, "/bots/models", nil, &answer); failed != nil {
		return nil, failed
	}
	// Only the ID and generation: the rest of the metadata is the trainer's
	models := make([]BotModel, 0, len(answer))
	for _, model := range answer {
		models = append(models, BotModel(model))
	}
	c.models, c.fetchedAt = models, now()
	return models, nil
}
