package game_objects

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// bouncyArrowAt returns a bouncy arrow at (x, y) with velocity (dx, dy), of a shooter that
// is far away.
func bouncyArrowAt(t *testing.T, clock Clock, x, y, dx, dy float64) *ArrowGameObject {
	t.Helper()
	shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, -5000, -5000)
	arrow := NewArrowGameObject("arrow-1", shooter, 0, 0, 1, noWrap, clock)
	for key, value := range map[string]interface{}{
		constants.StateX: x, constants.StateY: y, constants.StateDx: dx, constants.StateDy: dy,
		constants.StateKind: constants.ItemKindBouncy,
	} {
		arrow.SetState(key, value)
	}
	return arrow
}

func isGrounded(arrow *ArrowGameObject) bool {
	grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded)
	return grounded.(bool)
}

// testBox returns the four sides of a closed room, 20 px thick, around the inside from
// (20, 20) to (right, bottom). The floor is two blocks that join at x = 200.
func testBox(right, bottom float64) []GameObject {
	return []GameObject{
		NewBlockGameObject("ceiling", rectPoints(0, 0, right+20, 20)),
		NewBlockGameObject("left", rectPoints(0, 20, 20, bottom)),
		NewBlockGameObject("right", rectPoints(right, 20, right+20, bottom)),
		NewBlockGameObject("floor 1", rectPoints(0, bottom, 200, bottom+20)),
		NewBlockGameObject("floor 2", rectPoints(200, bottom, right+20, bottom+20)),
	}
}

func TestBouncyArrow_LandsOnFourthContact(t *testing.T) {
	t.Parallel()
	const tick = 20 * time.Millisecond
	const gravityDy = 8.0 // the dy one tick of gravity adds
	// Each arrow first touches a block in its first tick
	for _, tt := range []struct {
		name         string
		x, y, dx, dy float64
		mirrorX      bool
	}{
		{name: "floor", x: 300, y: 550, dx: 100, dy: 600},
		{name: "ceiling", x: 300, y: 50, dx: 100, dy: -600},
		{name: "right wall", x: 750, y: 300, dx: 600, dy: -50, mirrorX: true},
		{name: "left wall", x: 50, y: 300, dx: -600, dy: -50, mirrorX: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			arrow := bouncyArrowAt(t, clock, tt.x, tt.y, tt.dx, tt.dy)
			blocks := testBox(780, 580)
			step := func() {
				clock.Advance(tick)
				arrow.Handle(tickEvent(), blocks)
			}

			step()
			if got := arrow.bounces(); got != 1 {
				t.Fatalf("%d bounces after the first tick, want 1", got)
			}
			// Up to what gravity adds before and after the bounce
			wantDx, wantDy := 0.9*tt.dx, -0.9*tt.dy
			if tt.mirrorX {
				wantDx, wantDy = -0.9*tt.dx, 0.9*tt.dy
			}
			dx, dy := arrowValue(t, arrow, constants.StateDx), arrowValue(t, arrow, constants.StateDy)
			if math.Abs(dx-wantDx) > 1e-6 || math.Abs(dy-wantDy) > gravityDy+1e-6 {
				t.Errorf("velocity (%v, %v) after the bounce, want about (%v, %v)", dx, dy, wantDx, wantDy)
			}

			for ticks := 0; !isGrounded(arrow); ticks++ {
				if ticks > 1000 {
					t.Fatal("the arrow never landed")
				}
				if kind, _ := arrow.GetStateValue(constants.StateKind); kind != constants.ItemKindBouncy {
					t.Fatalf("the flying arrow has kind %q, want it bouncy", kind)
				}
				before := arrow.bounces()
				step()
				if isGrounded(arrow) && arrow.bounces() != 3 {
					t.Errorf("landed after %d bounces, want 3", arrow.bounces())
				}
				if after := arrow.bounces(); after < before || after > 3 {
					t.Errorf("%d bounces after %d, want them to go up to 3", after, before)
				}
			}

			// An ordinary arrow now: it stays there and can be picked up
			step()
			state := arrow.GetState()
			if state[constants.StateKind] != "" || state[constants.StateDx] != 0.0 || state[constants.StateDy] != 0.0 {
				t.Errorf("the landed arrow has state %v, want an ordinary one at rest", state)
			}
			x, y := state[constants.StateX].(float64), state[constants.StateY].(float64)
			step()
			if at := arrow.position(); at.X != x || at.Y != y {
				t.Errorf("the landed arrow moved from (%v, %v) to %v", x, y, *at)
			}
			// Its tip is at the block it landed on, also if it bounced in the same tick
			dir := state[constants.StateDir].(float64)
			beyond := geo.NewPoint(x+21*math.Cos(dir), y+21*math.Sin(dir))
			if !insideAny(beyond, solidPolygons(blocks)) {
				t.Errorf("the landed arrow at (%v, %v) points along %v, not at a block", x, y, dir)
			}

			player := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, x, y)
			player.SetState(constants.StateArrowCount, 0)
			player.Handle(tickEvent(), []GameObject{arrow})
			if isDead(t, player) || arrowCount(t, player) != 1 || player.heldItem() != "" {
				t.Errorf("dead = %v with %d arrows and item %q, want one picked up without an item",
					isDead(t, player), arrowCount(t, player), player.heldItem())
			}
		})
	}
}

// assertOutsideBlocks checks that no part of a flying arrow is in a block or outside the
// box, and the same for the tail of a landed one, whose tip touches the block.
func assertOutsideBlocks(t *testing.T, arrow *ArrowGameObject, blocks []GameObject, right, bottom float64) {
	t.Helper()
	solids := solidPolygons(blocks)
	points := []*geo.Point{arrow.position()}
	if line, flying := arrow.GetBoundingShape().(*geo.Line); flying {
		for part := 1.0; part <= 10; part++ {
			points = append(points, geo.NewPoint(
				line.A.X+part/10*(line.B.X-line.A.X), line.A.Y+part/10*(line.B.Y-line.A.Y)))
		}
	}
	const slop = 1e-6 // how far the tip can be past a surface by rounding
	for _, p := range points {
		if p.X < 20-slop || p.X > right+slop || p.Y < 20-slop || p.Y > bottom+slop {
			t.Fatalf("the arrow is at %v, outside the box", *p)
		}
		deep := true
		for _, off := range [][2]float64{{slop, 0}, {-slop, 0}, {0, slop}, {0, -slop}} {
			deep = deep && insideAny(geo.NewPoint(p.X+off[0], p.Y+off[1]), solids)
		}
		if deep {
			t.Fatalf("the arrow is at %v, in a block", *p)
		}
	}
}

func TestBouncyArrow_NeverInsideBlock(t *testing.T) {
	t.Parallel()
	const maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	ticks := []time.Duration{7 * time.Millisecond, 20 * time.Millisecond, 100 * time.Millisecond, 700 * time.Millisecond}

	fly := func(t *testing.T, tick time.Duration, blocks []GameObject, right, bottom, x, y, dx, dy float64) {
		t.Helper()
		clock := simclock.NewManualClock()
		arrow := bouncyArrowAt(t, clock, x, y, dx, dy)
		for elapsed := time.Duration(0); !isGrounded(arrow); elapsed += tick {
			if elapsed > time.Minute {
				t.Fatalf("the arrow from (%v, %v) at (%v, %v) never landed", x, y, dx, dy)
			}
			clock.Advance(tick)
			arrow.Handle(tickEvent(), blocks)
			assertOutsideBlocks(t, arrow, blocks, right, bottom)
		}
	}

	for _, tick := range ticks {
		t.Run("into a corner at "+tick.String()+" ticks", func(t *testing.T) {
			t.Parallel()
			const speed = maxSpeed / math.Sqrt2
			blocks := testBox(580, 580)
			for offset := -30.0; offset <= 30; offset++ {
				fly(t, tick, blocks, 580, 580, 500+offset, 500, speed, speed)
				fly(t, tick, blocks, 580, 580, 100+offset, 500, -speed, speed)
				fly(t, tick, blocks, 580, 580, 500+offset, 100, speed, -speed)
				fly(t, tick, blocks, 580, 580, 100+offset, 100, -speed, -speed)
			}
		})

		t.Run("anywhere at "+tick.String()+" ticks", func(t *testing.T) {
			t.Parallel()
			// With a pillar, two blocks that touch at a corner, and a shaft one cell wide
			blocks := append(testBox(580, 380),
				NewBlockGameObject("pillar", rectPoints(280, 200, 300, 380)),
				NewBlockGameObject("step 1", rectPoints(400, 200, 420, 220)),
				NewBlockGameObject("step 2", rectPoints(420, 220, 440, 240)),
				NewBlockGameObject("shaft", rectPoints(540, 100, 560, 300)),
			)
			random := rand.New(rand.NewSource(1)) //nolint:gosec // G404: a test that is the same on every run
			for range 200 {
				angle, speed := 2*math.Pi*random.Float64(), maxSpeed*random.Float64()
				// Places with room for an arrow in every direction
				x, y := 60+200*random.Float64(), 60+100*random.Float64()
				if random.Intn(2) == 0 {
					x += 280
				}
				fly(t, tick, blocks, 580, 380, x, y, speed*math.Cos(angle), speed*math.Sin(angle))
			}
		})
	}
}

// The map's blocks are merged rectangles, so one floor can be several blocks.
func TestBouncyArrow_WhereTwoBlocksJoin_BouncesOffTheFloor(t *testing.T) {
	t.Parallel()
	blocks := testBox(580, 380)
	for _, offset := range []float64{-1e-9, -1e-12, 0, 1e-12, 1e-9} {
		for _, dx := range []float64{400, -400} {
			t.Run(fmt.Sprintf("off by %v with dx %v", offset, dx), func(t *testing.T) {
				t.Parallel()
				contact := meetSurface(200-dx/10+offset, 380-40, dx, 400, 100, solidPolygons(blocks))
				if contact == nil || contact.normalX != 0 || contact.normalY != -1 {
					t.Errorf("contact %+v, want one with the floor", contact)
				}
			})
		}
	}
}

// On a tick long enough for gravity to turn it, an arrow meets the ceiling on its way up
// but is falling already.
func TestBouncyArrow_FallingAtTheCeiling_KeepsFalling(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	arrow := bouncyArrowAt(t, clock, 300, 45, 100, -30)
	clock.Advance(200 * time.Millisecond)

	arrow.Handle(tickEvent(), testBox(780, 580))

	if dy := arrowValue(t, arrow, constants.StateDy); dy <= 0 || arrow.bounces() > 1 {
		t.Errorf("dy = %v after %d bounces, want it falling after at most one", dy, arrow.bounces())
	}
}

func TestBouncyArrow_OutOfTheRoom_IsDestroyed(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	arrow := bouncyArrowAt(t, clock, 400, 300, 800, 0)
	clock.Advance(time.Hour)

	result := arrow.Handle(tickEvent(), nil)

	if len(result.RaisedEvents) != 1 || result.RaisedEvents[0].EventType != EventObjectDestroyed {
		t.Errorf("tick raised %v, want one %s event", result.RaisedEvents, EventObjectDestroyed)
	}
}
