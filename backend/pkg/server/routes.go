package server

import (
	"net/http"
	"strings"
)

// RegisterRoutes registers the server's HTTP and WebSocket endpoints on mux.
// POST /api/training/step is registered only when the training step API is enabled, and
// GET /internal/rooms only when the server has peers.
func (s *Server) RegisterRoutes(mux *http.ServeMux) {
	// Health check endpoint
	mux.HandleFunc("/health", s.HandleHealth)

	// WebSocket endpoint
	mux.HandleFunc("/ws", s.HandleWebSocket)

	// HTTP API endpoints
	mux.HandleFunc("/api/maps", s.HandleGetMaps)
	mux.HandleFunc("/api/items", s.HandleGetItems)
	mux.HandleFunc("/api/botModels", s.HandleGetBotModels)
	mux.HandleFunc("/api/createGame", s.HandleCreateGame)
	mux.HandleFunc("/api/joinGame", s.HandleJoinGame)
	mux.HandleFunc("/api/training/sessions", s.HandleGetTrainingSessions)
	if s.trainingStepAPIEnabled {
		mux.HandleFunc("/api/training/step", s.HandleTrainingStep)
	}

	// Route /api/rooms/ requests based on path pattern
	mux.HandleFunc("/api/rooms/", s.routeRoomRequest)

	// Where the peers ask for a room
	if s.peers != nil {
		mux.HandleFunc("GET "+peerRoomsPath, s.handlePeerRooms)
	}
}

// RegisterInternalRoutes registers the endpoint for the room directory on mux, whose server
// must listen where only the peers can reach it. The server must have peers.
func (s *Server) RegisterInternalRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET "+roomDirectoryPath, s.handleRoomDirectory)
}

// routeRoomRequest dispatches a request under /api/rooms/ by its path.
func (s *Server) routeRoomRequest(w http.ResponseWriter, r *http.Request) {
	// Check if this is a bot action endpoint: /api/rooms/{roomId}/players/{playerId}/action
	if strings.Contains(r.URL.Path, "/players/") && strings.HasSuffix(r.URL.Path, "/action") {
		s.HandleBotAction(w, r)
		return
	}
	// The game master moves a player to a team: /api/rooms/{roomId}/players/{playerId}/team
	if strings.Contains(r.URL.Path, "/players/") && strings.HasSuffix(r.URL.Path, teamPathSuffix) {
		s.HandleSetPlayerTeam(w, r)
		return
	}
	// Check if this is a bot management endpoint: /api/rooms/{roomId}/bots or /api/rooms/{roomId}/bots/{botId}
	if strings.Contains(r.URL.Path, "/bots") {
		// DELETE /api/rooms/{roomId}/bots/{botId} - count path segments to distinguish
		// Path format: /api/rooms/{roomId}/bots/{botId} = 6 segments
		// Path format: /api/rooms/{roomId}/bots = 5 segments
		pathSegments := strings.Split(r.URL.Path, "/")
		if len(pathSegments) == 6 || (r.Method == http.MethodOptions && len(pathSegments) == 6) {
			s.HandleRemoveBot(w, r)
			return
		}
		// GET /api/rooms/{roomId}/bots lists the bots, POST adds one
		if r.Method == http.MethodGet {
			s.HandleListBots(w, r)
			return
		}
		s.HandleAddBot(w, r)
		return
	}
	// Check if this is a reset endpoint: /api/rooms/{roomId}/reset
	if strings.HasSuffix(r.URL.Path, "/reset") {
		s.HandleResetGame(w, r)
		return
	}
	// Check if this is a stats endpoint: /api/rooms/{roomId}/stats
	if strings.HasSuffix(r.URL.Path, "/stats") {
		s.HandleGetRoomStats(w, r)
		return
	}
	// The game master's endpoints: /api/rooms/{roomId}/settings, /pause and /resume
	if strings.HasSuffix(r.URL.Path, settingsPathSuffix) {
		s.HandleChangeSettings(w, r)
		return
	}
	if strings.HasSuffix(r.URL.Path, pausePathSuffix) {
		s.HandlePauseMatch(w, r)
		return
	}
	if strings.HasSuffix(r.URL.Path, resumePathSuffix) {
		s.HandleResumeMatch(w, r)
		return
	}
	// Otherwise, handle as room state endpoint: /api/rooms/{roomId}/state
	s.HandleGetRoomState(w, r)
}
