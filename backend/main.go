package main

import (
	"log"
	"net/http"
	"strings"
	"time"

	"go-ws-server/pkg/server"
)

func main() {
	srv := server.NewServer()
	log.Printf("Starting server on :4000")

	// Health check endpoint
	http.HandleFunc("/health", srv.HandleHealth)

	// WebSocket endpoint
	http.HandleFunc("/ws", srv.HandleWebSocket)

	// HTTP API endpoints
	http.HandleFunc("/api/maps", srv.HandleGetMaps)
	http.HandleFunc("/api/createGame", srv.HandleCreateGame)
	http.HandleFunc("/api/joinGame", srv.HandleJoinGame)
	http.HandleFunc("/api/training/sessions", srv.HandleGetTrainingSessions)

	// Route /api/rooms/ requests based on path pattern
	http.HandleFunc("/api/rooms/", func(w http.ResponseWriter, r *http.Request) {
		// Check if this is a bot action endpoint: /api/rooms/{roomId}/players/{playerId}/action
		if strings.Contains(r.URL.Path, "/players/") && strings.HasSuffix(r.URL.Path, "/action") {
			srv.HandleBotAction(w, r)
			return
		}
		// Check if this is a bot management endpoint: /api/rooms/{roomId}/bots or /api/rooms/{roomId}/bots/{botId}
		if strings.Contains(r.URL.Path, "/bots") {
			// DELETE /api/rooms/{roomId}/bots/{botId} - count path segments to distinguish
			// Path format: /api/rooms/{roomId}/bots/{botId} = 6 segments
			// Path format: /api/rooms/{roomId}/bots = 5 segments
			pathSegments := strings.Split(r.URL.Path, "/")
			if len(pathSegments) == 6 || (r.Method == http.MethodOptions && len(pathSegments) == 6) {
				srv.HandleRemoveBot(w, r)
				return
			}
			// POST /api/rooms/{roomId}/bots
			srv.HandleAddBot(w, r)
			return
		}
		// Check if this is a reset endpoint: /api/rooms/{roomId}/reset
		if strings.HasSuffix(r.URL.Path, "/reset") {
			srv.HandleResetGame(w, r)
			return
		}
		// Check if this is a stats endpoint: /api/rooms/{roomId}/stats
		if strings.HasSuffix(r.URL.Path, "/stats") {
			srv.HandleGetRoomStats(w, r)
			return
		}
		// Otherwise, handle as room state endpoint: /api/rooms/{roomId}/state
		srv.HandleGetRoomState(w, r)
	})

	if err := newHTTPServer(":4000", http.DefaultServeMux).ListenAndServe(); err != nil {
		log.Fatal("ListenAndServe: ", err)
	}
}

// readHeaderTimeout bounds how long a client may take to send its request headers.
const readHeaderTimeout = 10 * time.Second

// newHTTPServer returns the server main runs, listening on addr and serving h.
//
// Only ReadHeaderTimeout is set, so a client that sends its headers slowly cannot hold a
// connection open. ReadTimeout, WriteTimeout and IdleTimeout stay at zero: with ReadTimeout
// at zero net/http clears the read deadline once the headers are read, and the WebSocket
// upgrade clears deadlines after the hijack, so long-lived /ws connections are not cut.
func newHTTPServer(addr string, h http.Handler) *http.Server {
	return &http.Server{
		Addr:              addr,
		Handler:           h,
		ReadHeaderTimeout: readHeaderTimeout,
	}
}
