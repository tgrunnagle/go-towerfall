package game_objects

import (
	"math"
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// The crumbling platform of these tests: 4 cells from (360, 400) to (440, 420).
const (
	testCrumbleLeft, testCrumbleTop     = 360.0, 400.0
	testCrumbleRight, testCrumbleBottom = 440.0, 420.0
)

func testCrumble() *CrumbleGameObject {
	return NewCrumbleGameObject("crumble", rectPoints(testCrumbleLeft, testCrumbleTop, testCrumbleRight, testCrumbleBottom))
}

// landedArrow returns an arrow of player that lies at (x, y), landed from a flight along
// (dx, dy), or with no landing direction when both are 0.
func landedArrow(player *PlayerGameObject, x, y, dx, dy float64) *ArrowGameObject {
	arrow := NewArrowGameObject("arrow", player, x+100, y, 0.5, func(x, y float64) (float64, float64) { return x, y }, player.clock)
	arrow.setStates(map[string]interface{}{
		constants.StateX:             x,
		constants.StateY:             y,
		constants.StateDx:            0.0,
		constants.StateDy:            0.0,
		constants.StateArrowGrounded: true,
	})
	if speed := math.Hypot(dx, dy); speed > 0 {
		arrow.landDir = geo.NewPoint(dx/speed, dy/speed)
	}
	return arrow
}

// distanceToTestCrumble returns how far (x, y) is from the platform of these tests.
func distanceToTestCrumble(x, y float64) float64 {
	dx := math.Max(0, math.Max(testCrumbleLeft-x, x-testCrumbleRight))
	dy := math.Max(0, math.Max(testCrumbleTop-y, y-testCrumbleBottom))
	return math.Hypot(dx, dy)
}

func TestCrumble_CarriesArrow(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name   string
		x, y   float64
		dx, dy float64
		want   bool
		// separates says that the 20 px rule for an arrow with no landing direction would
		// give the other answer, so the case tells the two rules apart
		separates bool
	}{
		{name: "steep landing on its top", x: 400, y: 381, dy: 1, want: true},
		{name: "shallow landing on its corner, tail 20.2 px from it", x: 341, y: 393, dx: 19, dy: 7, want: true, separates: true},
		{name: "level into its side, tail 21 px from it, within the slop", x: 339, y: 410, dx: 1, want: true, separates: true},
		{name: "level at its side, tail 23 px from it, past the slop", x: 337, y: 410, dx: 1},
		{name: "steep landing in a block beside it, tail 14 px from it", x: 448, y: 388, dx: 0.37, dy: 0.93, separates: true},
		{name: "steep landing in the floor under it", x: 400, y: 440, dy: 1},
		{name: "no landing direction, 20 px above it", x: 400, y: 380, want: true},
		{name: "no landing direction, 21 px above it", x: 400, y: 379},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 100, 100)
			arrow := landedArrow(player, tt.x, tt.y, tt.dx, tt.dy)
			if got := testCrumble().carriesArrow(arrow); got != tt.want {
				t.Errorf("carriesArrow = %v, want %v", got, tt.want)
			}
			if byDistance := distanceToTestCrumble(tt.x, tt.y) <= arrowRestReachPx; tt.separates && byDistance == tt.want {
				t.Errorf("the tail is %v px from the platform: the 20 px rule gives the same answer", distanceToTestCrumble(tt.x, tt.y))
			}
		})
	}
}

// An arrow that a black hole, a magnet or a full shooter's hand-back moves lies somewhere else
// than where its flight ended, so its landing direction no longer tells where its point is.
func TestCrumble_MovedArrow_ForgetsLandingDirection(t *testing.T) {
	t.Parallel()
	// It flew up into a ceiling 30 px above the platform, so its old direction points away from it
	const startX, startY = 400.0, 370.0
	under := geo.NewPoint(startX, testCrumbleTop-10)
	for _, tt := range []struct {
		name string
		move func(t *testing.T, player *PlayerGameObject, arrow *ArrowGameObject)
	}{
		{
			name: "a black hole slides it",
			move: func(t *testing.T, _ *PlayerGameObject, arrow *ArrowGameObject) {
				t.Helper()
				if !arrow.slideTowards(under, 10, nil) {
					t.Fatal("the arrow did not slide")
				}
			},
		},
		{
			name: "a magnet pulls it",
			move: func(t *testing.T, _ *PlayerGameObject, arrow *ArrowGameObject) {
				t.Helper()
				if !arrow.followMagnet(magnetPull{center: under, distance: 10}, nil, nil) {
					t.Fatal("the arrow did not move")
				}
			},
		},
		{
			name: "a shooter with no room for it takes it back",
			move: func(t *testing.T, player *PlayerGameObject, arrow *ArrowGameObject) {
				t.Helper()
				player.SetState(constants.StateX, startX)
				player.SetState(constants.StateY, testCrumbleTop-constants.PlayerRadius)
				player.SetState(constants.StateArrowCount, constants.PlayerMaxArrows)
				player.takeBack(arrow)
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 100, 100)
			arrow := landedArrow(player, startX, startY, 0, -1)
			crumble := testCrumble()
			if crumble.carriesArrow(arrow) {
				t.Fatal("the arrow lies on the platform before it moved")
			}
			tt.move(t, player, arrow)
			at := arrow.position()
			if d := distanceToTestCrumble(at.X, at.Y); d > arrowRestReachPx {
				t.Fatalf("the arrow moved to (%v, %v), %v px from the platform, want 20 at most", at.X, at.Y, d)
			}
			if !crumble.carriesArrow(arrow) {
				t.Error("the moved arrow does not lie on the platform: it kept its old landing direction")
			}
		})
	}
}
