package main

import (
	"log"
	"net/http"
	"os"

	"go-ws-server/pkg/server"
)

func main() {
	trainingStepAPIEnabled := os.Getenv(server.TrainingStepAPIEnvVar) == "true"
	srv := server.NewServer(server.WithTrainingStepAPI(trainingStepAPIEnabled))
	if trainingStepAPIEnabled {
		log.Printf("Training step API enabled (%s=true): stepped rooms and POST /api/training/step are available", server.TrainingStepAPIEnvVar)
	}

	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)

	log.Printf("Starting server on :4000")
	if err := http.ListenAndServe(":4000", mux); err != nil {
		log.Fatal("ListenAndServe: ", err)
	}
}
