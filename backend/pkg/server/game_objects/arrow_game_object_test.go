package game_objects

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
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

func TestArrowTick_FastestArrow_DoesNotSkipThinWall(t *testing.T) {
	t.Parallel()

	const cell = constants.BlockSizeUnitPixels
	const maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	// One cell thick and crossing at the middle of the room
	vertical := rectPoints(400, -1000, 400+cell, 2000)
	horizontal := rectPoints(-1000, 400, 2000, 400+cell)

	tests := []struct {
		name   string
		dx, dy float64
		wall   []*geo.Point
	}{
		{name: "down right into a vertical wall", dx: maxSpeed, dy: maxSpeed, wall: vertical},
		{name: "down right into a horizontal wall", dx: maxSpeed, dy: maxSpeed, wall: horizontal},
		{name: "up left into a vertical wall", dx: -maxSpeed, dy: -maxSpeed, wall: vertical},
		{name: "up left into a horizontal wall", dx: -maxSpeed, dy: -maxSpeed, wall: horizontal},
		// Gravity turns a level arrow within the tick, so that its shape at the end
		// of the tick reaches a little less far along x than its length
		{name: "level into a vertical wall", dx: maxSpeed, dy: 0, wall: vertical},
	}

	for _, tt := range tests {
		for _, tick := range []time.Duration{20 * time.Millisecond, 100 * time.Millisecond} {
			t.Run(tt.name+" at "+tick.String()+" ticks", func(t *testing.T) {
				t.Parallel()
				wall := NewBlockGameObject("wall", tt.wall)
				// The start runs back over one tick's travel, from where the arrow's tip
				// first touches the wall, on the diagonal through the room's middle
				const offsetStep = 0.02
				for offset := 0.0; offset <= maxSpeed*tick.Seconds(); offset += offsetStep {
					clock := simclock.NewManualClock()
					shooter := newTestPlayer(t, clock, 0, 400, 200)
					arrow := NewArrowGameObject("arrow-1", shooter, 500, 200, 1, func(x, y float64) (float64, float64) { return x, y }, clock)
					start := 400 - constants.ArrowLengthPx - offset
					if tt.dx < 0 {
						start = 400 + cell + constants.ArrowLengthPx + offset
					}
					arrow.SetState(constants.StateX, start)
					arrow.SetState(constants.StateY, start)
					arrow.SetState(constants.StateDx, tt.dx)
					arrow.SetState(constants.StateDy, tt.dy)

					for elapsed := time.Duration(0); elapsed < 500*time.Millisecond; elapsed += tick {
						clock.Advance(tick)
						arrow.Handle(tickEvent(), []GameObject{shooter, arrow, wall})
					}

					grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded)
					if !grounded.(bool) {
						t.Fatalf("arrow from (%v, %v) flew through the wall", start, start)
					}
					// Its tail comes to rest in the wall or at most its length before it
					key := constants.StateX
					if tt.wall[0].X != 400 {
						key = constants.StateY
					}
					at := stateFloat(t, arrow.GetState(), key)
					if at < 400-constants.ArrowLengthPx-1e-9 || at > 400+cell+constants.ArrowLengthPx+1e-9 {
						t.Fatalf("arrow from (%v, %v) landed at %s = %v, want at the wall", start, start, key, at)
					}
				}
			})
		}
	}
}

func TestArrowTick_LongTickOutOfTheRoom_IsDestroyed(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, 0, 400, 200)
	arrow := NewArrowGameObject("arrow-1", shooter, 500, 200, 1, func(x, y float64) (float64, float64) { return x, y }, clock)
	clock.Advance(time.Hour)

	result := arrow.Handle(tickEvent(), []GameObject{shooter, arrow})

	if len(result.RaisedEvents) != 1 || result.RaisedEvents[0].EventType != EventObjectDestroyed {
		t.Fatalf("tick raised %v, want one %s event", result.RaisedEvents, EventObjectDestroyed)
	}
	const limit = constants.RoomSizePixelsX + constants.ArrowDestroyDistancePx
	x := result.RaisedEvents[0].Data["x"].(float64)
	if x <= limit || x > limit+constants.ArrowLengthPx {
		t.Errorf("arrow destroyed at x = %v, want just past %v", x, limit)
	}
}
