package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"go-ws-server/pkg/server/types"

	sdklog "go.opentelemetry.io/otel/sdk/log"
)

// Throughput floor of the training step endpoint, in room-steps per second.
const trainingStepThroughputFloor = 2000.0

func TestHandleTrainingStep_Throughput_MeetsFloor(t *testing.T) {
	if testing.Short() {
		t.Skip("throughput test skipped under -short")
	}
	if raceEnabled {
		t.Skip("throughput test skipped under the race detector, which slows the simulation several times over")
	}
	// Not parallel: other tests running alongside would skew the measurement.

	const (
		roomCount     = 8
		requests      = 2000
		ticksPerStep  = 4
		resetInterval = 100
	)
	// With an exporting provider, as on a backend with a SIEM endpoint
	provider := sdklog.NewLoggerProvider(sdklog.WithProcessor(sdklog.NewBatchProcessor(&siemRecorder{})))
	t.Cleanup(func() { _ = provider.Shutdown(context.Background()) })
	s := NewServer(WithTrainingStepAPI(true), WithLoggerProvider(provider))
	rooms := make([]steppedPair, roomCount)
	for i := range rooms {
		rooms[i] = newSteppedPair(t, s, nil)
	}

	// Build every request body up front, so only the handler is timed. Each room
	// resets once per resetInterval steps, staggered so that resets spread over
	// the requests; the other steps carry the scripted running, jumping and
	// shooting actions.
	bodies := make([][]byte, requests)
	for n := range requests {
		entries := make([]TrainingStepRoomRequest, roomCount)
		for i, p := range rooms {
			if (n+i*resetInterval/roomCount)%resetInterval == 0 {
				entries[i] = TrainingStepRoomRequest{RoomID: p.room.ID, PlayerToken: p.firstToken, Reset: true}
				continue
			}
			first, second := scriptedStepActions(n + i)
			actions := map[string][]types.BotAction{}
			if first != nil {
				actions[p.firstID] = first
			}
			if second != nil {
				actions[p.secondID] = second
			}
			entries[i] = p.entry(actions)
		}
		body, err := json.Marshal(TrainingStepRequest{TicksPerStep: ticksPerStep, Rooms: entries})
		if err != nil {
			t.Fatalf("Failed to marshal request %d: %v", n, err)
		}
		bodies[n] = body
	}

	start := time.Now()
	for n, body := range bodies {
		req := httptest.NewRequest(http.MethodPost, "/api/training/step", bytes.NewReader(body))
		rr := httptest.NewRecorder()
		s.HandleTrainingStep(rr, req)
		if rr.Code != http.StatusOK || bytes.Contains(rr.Body.Bytes(), []byte(`"errorCode"`)) {
			t.Fatalf("request %d failed: status %d, body %s", n, rr.Code, rr.Body.String())
		}
	}
	elapsed := time.Since(start)

	roomSteps := float64(requests * roomCount)
	rate := roomSteps / elapsed.Seconds()
	t.Logf("%d room-steps in %v: %.0f room-steps/s (floor %.0f)", requests*roomCount, elapsed, rate, trainingStepThroughputFloor)
	if rate < trainingStepThroughputFloor {
		t.Errorf("throughput %.0f room-steps/s, want at least %.0f", rate, trainingStepThroughputFloor)
	}
}
