package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"os"
	"time"

	"go-ws-server/pkg/server"
	"go-ws-server/pkg/siemexport"
)

// port is the port the server listens on, and its peers too.
const port = "4000"

func main() {
	srv, err := newServer(os.Getenv)
	if err != nil {
		log.Fatal("The server does not start: ", err)
	}

	failed := make(chan error)
	for _, httpServer := range newHTTPServers(srv) {
		log.Printf("Starting server on %s", httpServer.Addr)
		go func() {
			failed <- fmt.Errorf("listen and serve on %s: %w", httpServer.Addr, httpServer.ListenAndServe())
		}()
	}
	srv.StartDirectoryRounds(context.Background())
	log.Fatal("The server stops: ", <-failed)
}

// newHTTPServers returns the HTTP servers that serve srv: the one that clients use, and with
// peers one more that only the peers use.
func newHTTPServers(srv *server.Server) []*http.Server {
	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	servers := []*http.Server{newHTTPServer(":"+port, mux)}
	if srv.HasPeers() {
		internalMux := http.NewServeMux()
		srv.RegisterInternalRoutes(internalMux)
		servers = append(servers, newHTTPServer(":"+server.RoomDirectoryPort, internalMux))
	}
	return servers
}

// newServer returns the game server that the environment variables read by getenv ask for.
func newServer(getenv func(string) string) (*server.Server, error) {
	trainingStepAPIEnabled := getenv(server.TrainingStepAPIEnvVar) == "true"
	limitOptions, err := server.ClientLimitOptions(getenv(server.RateLimitProxyHopsEnvVar))
	if err != nil {
		return nil, fmt.Errorf("client limits: %w", err)
	}
	options := append([]server.ServerOption{
		server.WithTrainingStepAPI(trainingStepAPIEnabled),
		server.WithPeers(getenv(server.PeersHostEnvVar), port),
	}, limitOptions...)
	options = append(options, siemexport.ServerOptions(getenv(siemexport.EndpointEnvVar))...)
	srv := server.NewServer(options...)
	if trainingStepAPIEnabled {
		log.Printf("Training step API enabled (%s=true): stepped and accelerated rooms and POST /api/training/step are available, and the limit of %d rooms is off", server.TrainingStepAPIEnvVar, server.MaxRooms)
	}
	return srv, nil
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
