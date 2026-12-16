package main

import (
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
	trainingStepAPIEnabled := os.Getenv(server.TrainingStepAPIEnvVar) == "true"
	options := append([]server.ServerOption{
		server.WithTrainingStepAPI(trainingStepAPIEnabled),
		server.WithPeers(os.Getenv(server.PeersHostEnvVar), port),
	},
		siemexport.ServerOptions(os.Getenv(siemexport.EndpointEnvVar))...)
	srv := server.NewServer(options...)
	if trainingStepAPIEnabled {
		log.Printf("Training step API enabled (%s=true): stepped and accelerated rooms and POST /api/training/step are available, and the limit of %d rooms is off", server.TrainingStepAPIEnvVar, server.MaxRooms)
	}

	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)

	log.Printf("Starting server on :%s", port)
	if err := newHTTPServer(":"+port, mux).ListenAndServe(); err != nil {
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
