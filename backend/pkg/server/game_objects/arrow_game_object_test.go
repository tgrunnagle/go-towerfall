package game_objects

import (
	"encoding/json"
	"math"
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

func TestArrowGetState_NoDirection_EncodesWithoutNaN(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		toX, toY   float64
		powerRatio float64
	}{
		{name: "shot with no power", toX: 600, toY: 200, powerRatio: 0},
		{name: "aimed at the shooter's own position", toX: 400, toY: 200, powerRatio: 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			shooter := newTestPlayer(t, clock, 0, 400, 200)
			shooter.SetState(constants.StateX, 400.0)
			shooter.SetState(constants.StateY, 200.0)
			arrow := NewArrowGameObject("arrow-1", shooter, tt.toX, tt.toY, tt.powerRatio, func(x, y float64) (float64, float64) { return x, y }, clock)

			state := arrow.GetState()
			for _, key := range []string{constants.StateX, constants.StateY, constants.StateDx, constants.StateDy} {
				if value := stateFloat(t, state, key); math.IsNaN(value) {
					t.Errorf("arrow state %q is NaN", key)
				}
			}
			if dir, ok := state[constants.StateDir]; ok {
				t.Errorf("arrow at rest has dir %v, want none", dir)
			}
			if _, err := json.Marshal(state); err != nil {
				t.Errorf("arrow state does not encode as JSON: %v", err)
			}
		})
	}
}
