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
		{name: "full charge aimed at the shooter's own position", toX: 400, toY: 200, powerRatio: 1},
		{name: "tap aimed at the shooter's own position", toX: 400, toY: 200, powerRatio: 0},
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
			if dx, dy := stateFloat(t, state, constants.StateDx), stateFloat(t, state, constants.StateDy); dx != 0 || dy != 0 {
				t.Errorf("arrow with no direction has velocity (%v, %v), want none", dx, dy)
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
		name       string
		toX, toY   float64
		powerRatio float64
		wantDir    float64
		wantSpeed  float64 // px/s
	}{
		{name: "half power aimed right", toX: 600, toY: 200, powerRatio: 0.5, wantDir: 0, wantSpeed: 550},
		{name: "half power aimed down and left", toX: 300, toY: 300, powerRatio: 0.5, wantDir: 3 * math.Pi / 4, wantSpeed: 550},
		{name: "no power", toX: 600, toY: 200, powerRatio: 0, wantDir: 0, wantSpeed: 300},
		{name: "negative power", toX: 600, toY: 200, powerRatio: -0.002, wantDir: 0, wantSpeed: 300},
		{name: "full power", toX: 600, toY: 200, powerRatio: 1, wantDir: 0, wantSpeed: 800},
		{name: "more than full power", toX: 600, toY: 200, powerRatio: 1.5, wantDir: 0, wantSpeed: 800},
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
			dx, dy := stateFloat(t, state, constants.StateDx), stateFloat(t, state, constants.StateDy)
			if speed := math.Hypot(dx, dy); math.Abs(speed-tt.wantSpeed) > 1e-9 {
				t.Errorf("arrow speed = %v, want %v", speed, tt.wantSpeed)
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

func TestArrowFlight_FullCharge_KeepsItsAim(t *testing.T) {
	t.Parallel()

	const tick = 20 * time.Millisecond
	const gravityDy = 8.0 // the dy one 20 ms tick of gravity adds
	const maxDy = 800.0   // 40 m/s
	walls := []GameObject{
		NewBlockGameObject("top", rectPoints(0, 0, 800, 20)),
		NewBlockGameObject("bottom", rectPoints(0, 780, 800, 800)),
		NewBlockGameObject("left", rectPoints(0, 0, 20, 800)),
		NewBlockGameObject("right", rectPoints(780, 0, 800, 800)),
	}

	for _, aim := range []struct {
		name string
		x, y float64
	}{
		{"right", 1, 0}, {"down right", 1, 1}, {"down", 0, 1}, {"down left", -1, 1},
		{"left", -1, 0}, {"up left", -1, -1}, {"up", 0, -1}, {"up right", 1, -1},
	} {
		t.Run(aim.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 400)
			roomObjects := append([]GameObject{shooter}, walls...)
			toX, toY := 400+100*aim.x, 400+100*aim.y
			shooter.Handle(clickEvent(shooter.GetID(), true, toX, toY), roomObjects)
			clock.Advance(800 * time.Millisecond)
			arrow := shotArrow(t, shooter.Handle(clickEvent(shooter.GetID(), false, toX, toY), roomObjects))

			launchDx, launchDy := arrowValue(t, arrow, constants.StateDx), arrowValue(t, arrow, constants.StateDy)
			length := math.Hypot(aim.x, aim.y)
			assertNear(t, "launch dx", launchDx, 800*aim.x/length)
			assertNear(t, "launch dy", launchDy, 800*aim.y/length)

			for i := 1; i <= 200; i++ {
				clock.Advance(tick)
				arrow.Handle(tickEvent(), roomObjects)
				if grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded); grounded.(bool) {
					if i < 10 {
						t.Fatalf("arrow landed on tick %d, want a longer flight", i)
					}
					return
				}
				if dx := arrowValue(t, arrow, constants.StateDx); dx != launchDx {
					t.Fatalf("dx on tick %d = %v, want the launch dx %v", i, dx, launchDx)
				}
				assertNear(t, "dy", arrowValue(t, arrow, constants.StateDy), math.Min(launchDy+float64(i)*gravityDy, maxDy))
			}
			t.Fatal("arrow never landed")
		})
	}
}

// flyIntoWall places a flying arrow at (start, start) with velocity (dx, dy), ticks
// it for half a second, and returns it. It fails the test if the arrow did not land.
func flyIntoWall(t *testing.T, start, dx, dy float64, tick time.Duration, wall GameObject) *ArrowGameObject {
	t.Helper()
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, 0, 400, 200)
	arrow := NewArrowGameObject("arrow-1", shooter, 500, 200, 1, func(x, y float64) (float64, float64) { return x, y }, clock)
	arrow.SetState(constants.StateX, start)
	arrow.SetState(constants.StateY, start)
	arrow.SetState(constants.StateDx, dx)
	arrow.SetState(constants.StateDy, dy)
	for elapsed := time.Duration(0); elapsed < 500*time.Millisecond; elapsed += tick {
		clock.Advance(tick)
		arrow.Handle(tickEvent(), []GameObject{shooter, arrow, wall})
	}
	if grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded); !grounded.(bool) {
		t.Fatalf("arrow from (%v, %v) flew through the wall", start, start)
	}
	return arrow
}

func TestArrowTick_FastestArrow_DoesNotSkipThinWall(t *testing.T) {
	t.Parallel()

	const maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	const length = constants.ArrowLengthPx
	// The walls are one cell thick and cross in the middle of the room
	const wallStart, wallEnd = 400.0, 400.0 + constants.BlockSizeUnitPixels
	vertical := rectPoints(wallStart, -1000, wallEnd, 2000)
	horizontal := rectPoints(-1000, wallStart, 2000, wallEnd)

	tests := []struct {
		name   string
		dx, dy float64
		wall   []*geo.Point
		axis   string // the state key of the coordinate across the wall
	}{
		{name: "down right into a vertical wall", dx: maxSpeed, dy: maxSpeed, wall: vertical, axis: constants.StateX},
		{name: "down right into a horizontal wall", dx: maxSpeed, dy: maxSpeed, wall: horizontal, axis: constants.StateY},
		{name: "up left into a vertical wall", dx: -maxSpeed, dy: -maxSpeed, wall: vertical, axis: constants.StateX},
		{name: "up left into a horizontal wall", dx: -maxSpeed, dy: -maxSpeed, wall: horizontal, axis: constants.StateY},
		// Gravity turns a level arrow within the tick, so that its shape at the end
		// of the tick reaches a little less far along x than its length
		{name: "level into a vertical wall", dx: maxSpeed, dy: 0, wall: vertical, axis: constants.StateX},
	}

	for _, tt := range tests {
		for _, tick := range []time.Duration{20 * time.Millisecond, 100 * time.Millisecond} {
			t.Run(tt.name+" at "+tick.String()+" ticks", func(t *testing.T) {
				t.Parallel()
				wall := NewBlockGameObject("wall", tt.wall)
				// Start where the arrow's tip first touches the wall, and from there back
				// over one tick's travel
				for offset := 0.0; offset <= maxSpeed*tick.Seconds(); offset += 0.02 {
					start := wallStart - length - offset
					if tt.dx < 0 {
						start = wallEnd + length + offset
					}
					arrow := flyIntoWall(t, start, tt.dx, tt.dy, tick, wall)
					// Its tail comes to rest in the wall or at most its length before it
					at := arrowValue(t, arrow, tt.axis)
					if at < wallStart-length-1e-9 || at > wallEnd+length+1e-9 {
						t.Fatalf("arrow from (%v, %v) landed at %s = %v, want at the wall", start, start, tt.axis, at)
					}
				}
			})
		}
	}
}

// An arrow flying level under a floor on the bottom edge, past the edge where the floor is
// solid but not drawn, stops at the floor's solid shape, with ticks short and long enough
// to sweep. A block solid only where it is drawn lets it pass under.
func TestArrowTick_UnderEdgeFloor_StopsAtItsSolidShape(t *testing.T) {
	t.Parallel()

	const maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	const length = constants.ArrowLengthPx
	// A floor on the bottom edge of a 600 px high room, from x=100 to 300, solid down to
	// the wrap line at y=640. The arrow flies left at y=620, under the drawn floor.
	const floorLeft, floorRight, y = 100.0, 300.0, 620.0
	drawn := rectPoints(floorLeft, 580, floorRight, 600)
	solid := rectPoints(floorLeft, 580, floorRight, 600+constants.RoomWrapDistancePx)

	for _, tick := range []time.Duration{20 * time.Millisecond, 100 * time.Millisecond} {
		t.Run(tick.String()+" ticks", func(t *testing.T) {
			t.Parallel()
			for _, tt := range []struct {
				name      string
				floor     GameObject
				wantLands bool
			}{
				{"edge block", NewEdgeBlockGameObject("floor", drawn, solid), true},
				{"block solid where drawn", NewBlockGameObject("floor", drawn), false},
			} {
				clock := simclock.NewManualClock()
				shooter := newTestPlayer(t, clock, 0, 400, 200)
				arrow := NewArrowGameObject("arrow-1", shooter, 0, y, 1, noWrap, clock)
				arrow.SetState(constants.StateX, floorRight+length+maxSpeed*tick.Seconds())
				arrow.SetState(constants.StateY, y)
				arrow.SetState(constants.StateDx, -maxSpeed)
				arrow.SetState(constants.StateDy, 0.0)
				for range 5 {
					clock.Advance(tick)
					arrow.Handle(tickEvent(), []GameObject{shooter, arrow, tt.floor})
				}
				grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded)
				if grounded.(bool) != tt.wantLands {
					t.Fatalf("%s: landed = %v, want %v", tt.name, grounded, tt.wantLands)
				}
				x := arrowValue(t, arrow, constants.StateX)
				// Its tail comes to rest in the floor or at most its length beside it
				if tt.wantLands && (x < floorLeft || x > floorRight+length+1e-9) {
					t.Errorf("%s: landed at x = %v, want at the floor's side, x=%v", tt.name, x, floorRight)
				}
				if !tt.wantLands && x >= floorRight {
					t.Errorf("%s: at x = %v, want past the floor's side, x=%v, to show it passes under", tt.name, x, floorRight)
				}
			}
		})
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

// hitTarget ticks a full-charge level arrow from (startX, y) towards target, pinned
// in place, and reports whether the target died within half a second.
func hitTarget(t *testing.T, startX, y float64, tick time.Duration, targetFirst bool, blocks ...GameObject) bool {
	t.Helper()
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, startX, y)
	target := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	arrow := NewArrowGameObject("arrow-1", shooter, startX+100, y, 1, func(x, y float64) (float64, float64) { return x, y }, clock)
	roomObjects := append([]GameObject{arrow, target}, blocks...)
	for elapsed := time.Duration(0); elapsed < 500*time.Millisecond; elapsed += tick {
		clock.Advance(tick)
		pinInPlace(target, clock)
		if targetFirst {
			target.Handle(tickEvent(), roomObjects)
			arrow.Handle(tickEvent(), roomObjects)
		} else {
			arrow.Handle(tickEvent(), roomObjects)
			target.Handle(tickEvent(), roomObjects)
		}
		if isDead(t, target) {
			return true
		}
	}
	return false
}

func TestArrowTick_FastArrow_DoesNotSkipPlayer(t *testing.T) {
	t.Parallel()

	const speed = constants.ArrowMaxLaunchSpeedMetersPerSec * constants.PxPerMeter
	// One cell thick, behind the target as the arrow flies
	wall := NewBlockGameObject("wall", rectPoints(425, 0, 445, 600))

	for _, tick := range []time.Duration{20 * time.Millisecond, 42 * time.Millisecond, 100 * time.Millisecond} {
		for _, tt := range []struct {
			name        string
			targetFirst bool
			blocks      []GameObject
		}{
			{name: "target ticks first", targetFirst: true},
			{name: "arrow ticks first", targetFirst: false},
			{name: "target in front of a wall", targetFirst: true, blocks: []GameObject{wall}},
		} {
			t.Run(tt.name+" at "+tick.String()+" ticks", func(t *testing.T) {
				t.Parallel()
				for _, y := range []float64{290, 300} {
					for offset := 0.0; offset <= speed*tick.Seconds(); offset += 0.1 {
						if !hitTarget(t, 350-offset, y, tick, tt.targetFirst, tt.blocks...) {
							t.Fatalf("arrow from (%v, %v) flew through the player", 350-offset, y)
						}
					}
				}
			})
		}
	}
}

func TestArrowTick_LongTick_SparesPlayersOffItsPath(t *testing.T) {
	t.Parallel()

	const tick = 100 * time.Millisecond // moves the arrow 80 px
	tests := []struct {
		name      string
		startX, y float64
		blocks    []GameObject
	}{
		{name: "50 px below the path", startX: 340, y: 250},
		{name: "behind a wall", startX: 320, y: 300, blocks: []GameObject{NewBlockGameObject("wall", rectPoints(350, 0, 370, 600))}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if hitTarget(t, tt.startX, tt.y, tick, true, tt.blocks...) {
				t.Error("arrow killed the player")
			}
		})
	}
}

// levelArrow shoots a full-charge arrow to the right from (x, 300).
func levelArrow(t *testing.T, clock Clock, x float64, wrapPosition func(float64, float64) (float64, float64)) *ArrowGameObject {
	t.Helper()
	shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, x, 300)
	return NewArrowGameObject("arrow-1", shooter, x+100, 300, 1, wrapPosition, clock)
}

func noWrap(x, y float64) (float64, float64) { return x, y }

func TestArrowTick_LongTickAcrossTheRoomsEdge_SparesPlayersInside(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	arrow := levelArrow(t, clock, 780, func(x, y float64) (float64, float64) {
		if x > 840 {
			return -40, y
		}
		return x, y
	})

	clock.Advance(100 * time.Millisecond)
	arrow.Handle(tickEvent(), nil)
	if x := arrowValue(t, arrow, constants.StateX); x != -40 {
		t.Fatalf("setup: arrow x = %v, want it wrapped to -40", x)
	}
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	player.Handle(tickEvent(), []GameObject{arrow})

	if isDead(t, player) {
		t.Error("an arrow that wrapped at the room's edge killed a player in its middle")
	}
}

func TestArrowTick_ShortTickAfterLongTick_ForgetsTheLongMove(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	arrow := levelArrow(t, clock, 300, noWrap)

	for _, tick := range []time.Duration{100 * time.Millisecond, 20 * time.Millisecond} {
		clock.Advance(tick)
		arrow.Handle(tickEvent(), nil)
	}
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 335, 300)
	player.Handle(tickEvent(), []GameObject{arrow})

	if isDead(t, player) {
		t.Error("arrow killed a player on the path of the tick before its last")
	}
}

func TestPlayerTick_ArrowLandedEarlier_PicksItUp(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	arrow := levelArrow(t, clock, 340, noWrap)
	roomObjects := []GameObject{arrow, NewBlockGameObject("wall", rectPoints(430, 0, 450, 600))}

	for range 2 { // the first tick lands the arrow
		clock.Advance(100 * time.Millisecond)
		arrow.Handle(tickEvent(), roomObjects)
	}
	player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	player.SetState(constants.StateArrowCount, 0)
	player.Handle(tickEvent(), roomObjects)

	if isDead(t, player) {
		t.Error("a landed arrow killed a player who walked up to it")
	}
	if got := arrowCount(t, player); got != 1 {
		t.Errorf("arrow count = %d, want 1 (picked up)", got)
	}
}

func TestPlayerTick_ArrowPassedTwoPlayers_KillsOnlyTheFirst(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	arrow := levelArrow(t, clock, 340, noWrap)

	clock.Advance(100 * time.Millisecond)
	arrow.Handle(tickEvent(), nil)
	first := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 385, 300)
	second := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 395, 300)
	first.Handle(tickEvent(), []GameObject{arrow})
	second.Handle(tickEvent(), []GameObject{arrow})

	if !isDead(t, first) || isDead(t, second) {
		t.Errorf("dead: first %v, second %v; want only the first", isDead(t, first), isDead(t, second))
	}
}
