package game_objects

import (
	"encoding/json"
	"math"
	"testing"
	"time"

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
		{name: "negative power from a clock stepped backward", toX: 600, toY: 200, powerRatio: -0.002},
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
			if center := arrow.GetBoundingShape().GetCenter(); math.IsNaN(center.X) || math.IsNaN(center.Y) {
				t.Errorf("arrow at rest has a NaN bounding shape center %+v", *center)
			}
		})
	}
}

func TestArrowGetState_Moving_ReportsVelocityAndDirection(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		toX, toY float64
		wantDir  float64
	}{
		{name: "aimed right", toX: 600, toY: 200, wantDir: 0},
		{name: "aimed down and left", toX: 300, toY: 300, wantDir: 3 * math.Pi / 4},
	}

	const powerRatio = 0.5
	wantSpeed := math.Sqrt(2*powerRatio*constants.ArrowMaxPowerNewton/constants.ArrowMassKg) * constants.PxPerMeter

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			shooter := newTestPlayer(t, clock, 0, 400, 200)
			shooter.SetState(constants.StateX, 400.0)
			shooter.SetState(constants.StateY, 200.0)
			arrow := NewArrowGameObject("arrow-1", shooter, tt.toX, tt.toY, powerRatio, func(x, y float64) (float64, float64) { return x, y }, clock)

			state := arrow.GetState()
			dx, dy := stateFloat(t, state, constants.StateDx), stateFloat(t, state, constants.StateDy)
			if speed := math.Hypot(dx, dy); math.Abs(speed-wantSpeed) > 1e-9 {
				t.Errorf("arrow speed = %v, want %v", speed, wantSpeed)
			}
			dir := stateFloat(t, state, constants.StateDir)
			if math.Abs(dir-tt.wantDir) > 1e-9 {
				t.Errorf("dir = %v, want %v", dir, tt.wantDir)
			}
			if math.Abs(dir-math.Atan2(dy, dx)) > 1e-12 {
				t.Errorf("dir = %v, want atan2(dy, dx) = %v", dir, math.Atan2(dy, dx))
			}
			if tt.toY == 200 && (dx <= 0 || dy != 0) {
				t.Errorf("arrow aimed right has dx = %v, dy = %v; want dx > 0 and dy == 0", dx, dy)
			}
		})
	}
}

// Players fall under their own gravity, which must not reach arrows.
func TestArrowFlight_KeepsArrowGravity(t *testing.T) {
	t.Parallel()
	const gravityDy = 8.0 // the dy one 20 ms tick of gravity adds
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, 0, 400, 200)
	arrow := NewArrowGameObject("arrow-1", shooter, 500, 200, 0.1, func(x, y float64) (float64, float64) { return x, y }, clock)
	for tick := 1; tick <= 20; tick++ {
		clock.Advance(20 * time.Millisecond)
		arrow.Handle(tickEvent(), []GameObject{shooter, arrow})
		dy, _ := arrow.GetStateValue(constants.StateDy)
		assertNear(t, "dy", dy.(float64), float64(tick)*gravityDy)
	}
}
