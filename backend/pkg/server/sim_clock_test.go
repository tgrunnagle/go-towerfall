package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/simclock"
)

func TestIsTrainingComplete_ManualClock_UsesSimTime(t *testing.T) {
	t.Parallel()

	clock := simclock.NewManualClock()
	room, err := NewGameRoomWithTrainingConfig("test-id", "test-room", "PASSWORD", "ABCD", "meta/default.json", nil, &TrainingOptions{
		Enabled:            true,
		MaxGameDurationSec: 60,
	}, WithClock(clock))
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}

	steps := []struct {
		name         string
		advance      time.Duration
		sleep        time.Duration
		wantElapsed  float64
		wantComplete bool
	}{
		{name: "at start", wantElapsed: 0, wantComplete: false},
		{name: "real time passes, sim clock does not", sleep: 50 * time.Millisecond, wantElapsed: 0, wantComplete: false},
		{name: "just short of the limit", advance: 59*time.Second + 999*time.Millisecond, wantElapsed: 59.999, wantComplete: false},
		{name: "at the limit", advance: time.Millisecond, wantElapsed: 60, wantComplete: true},
		{name: "past the limit", advance: time.Second, wantElapsed: 61, wantComplete: true},
	}

	for _, step := range steps {
		time.Sleep(step.sleep)
		clock.Advance(step.advance)
		if got := room.GetTrainingElapsedSeconds(); math.Abs(got-step.wantElapsed) > 1e-9 {
			t.Errorf("%s: GetTrainingElapsedSeconds() = %v, want %v", step.name, got, step.wantElapsed)
		}
		if got := room.IsTrainingComplete(); got != step.wantComplete {
			t.Errorf("%s: IsTrainingComplete() = %v, want %v", step.name, got, step.wantComplete)
		}
	}
}
