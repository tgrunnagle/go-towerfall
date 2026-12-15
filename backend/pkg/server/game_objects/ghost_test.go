package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

// ghostArrowAt returns a ghost arrow at (x, y) with velocity (dx, dy), shot now by a player
// that is far away.
func ghostArrowAt(t *testing.T, clock Clock, x, y, dx, dy float64) *ArrowGameObject {
	t.Helper()
	arrow := bouncyArrowAt(t, clock, x, y, dx, dy)
	arrow.SetState(constants.StateKind, constants.ItemKindGhost)
	return arrow
}

// The time runs out in the middle of one tick, which takes the arrow 160 px to the right,
// with the middle of its way at x = 180.
func TestGhostArrow_ExpiresInsideOneTick(t *testing.T) {
	t.Parallel()
	wall := func(id string, left, right float64) GameObject {
		return NewBlockGameObject(id, rectPoints(left, 0, right, 400))
	}
	for _, tt := range []struct {
		name   string
		blocks []GameObject
		landed bool
		minX   float64
		maxX   float64
	}{
		{name: "passes what it met in time", blocks: []GameObject{wall("early", 130, 150)}, minX: 260, maxX: 260},
		{
			name:   "lands on the first block after",
			blocks: []GameObject{wall("early", 130, 150), wall("late", 230, 250)},
			landed: true, minX: 210, maxX: 230,
		},
		{
			name: "stays a ghost until it is clear",
			// The arrow is inside this one when its time is up
			blocks: []GameObject{wall("around", 150, 210), wall("late", 250, 270)},
			landed: true, minX: 230, maxX: 250,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			arrow := ghostArrowAt(t, clock, 100, 200, 800, 0)
			arrow.CreatedAt = clock.Now().Add(100*time.Millisecond - ghostDuration)
			clock.Advance(200 * time.Millisecond)
			arrow.Handle(tickEvent(), tt.blocks)

			if kind, _ := arrow.GetStateValue(constants.StateKind); kind != "" {
				t.Errorf("kind = %q, want an ordinary arrow", kind)
			}
			if got := isGrounded(arrow); got != tt.landed {
				t.Errorf("landed = %v, want %v", got, tt.landed)
			}
			if x := arrow.position().X; x < tt.minX || x > tt.maxX {
				t.Errorf("x = %v, want %v to %v", x, tt.minX, tt.maxX)
			}
		})
	}
}

// Blocks that the arrow meets all the way of a tick leave it a ghost.
func TestGhostArrow_NotClear_StaysGhost(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name   string
		dx, dy float64
		block  GameObject
		tick   time.Duration
	}{
		{name: "inside a block", dx: 800, block: NewBlockGameObject("block", rectPoints(0, 0, 400, 400)), tick: 100 * time.Millisecond},
		// Neither its tail nor its tip is in this one
		{name: "across a corner", dx: 100, dy: 100, block: NewBlockGameObject("block", rectPoints(108, 190, 140, 210)), tick: time.Millisecond},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			arrow := ghostArrowAt(t, clock, 100, 200, tt.dx, tt.dy)
			arrow.CreatedAt = clock.Now().Add(-ghostDuration)
			clock.Advance(tt.tick)
			arrow.Handle(tickEvent(), []GameObject{tt.block})

			if kind, _ := arrow.GetStateValue(constants.StateKind); kind != constants.ItemKindGhost {
				t.Errorf("kind = %q, want it to stay a ghost", kind)
			}
			wantX := 100 + tt.dx*tt.tick.Seconds()
			if x := arrow.position().X; isGrounded(arrow) || math.Abs(x-wantX) > 1e-9 {
				t.Errorf("grounded = %v at x = %v, want it flying at x = %v", isGrounded(arrow), x, wantX)
			}
		})
	}
}
