package game_objects

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// An extra arrow of a split shot vanishes splitExtraLifetime after it landed, also if a magnet
// dropped it in between, whether it has landed again by then or not.
func TestArrowDrop_ExtraArrow_KeepsItsTime(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name         string
		hasGround    bool
		dropped      time.Duration // before the end of its time
		wantGrounded bool
	}{
		{name: "landed again", hasGround: true, dropped: 2 * time.Second, wantGrounded: true},
		{name: "still falling", dropped: time.Second},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			checkExtraArrowVanishes(t, tt.hasGround, tt.dropped, tt.wantGrounded)
		})
	}
}

func checkExtraArrowVanishes(t *testing.T, hasGround bool, dropped time.Duration, wantGrounded bool) {
	t.Helper()
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	noWrap := func(x, y float64) (float64, float64) { return x, y }
	arrow := newDroppedArrowGameObject("arrow", shooter, noWrap, clock)
	arrow.extra = true
	objects := []GameObject{arrow}
	if hasGround {
		objects = append(objects, NewBlockGameObject("ground", []*geo.Point{
			geo.NewPoint(0, 500), geo.NewPoint(800, 500), geo.NewPoint(800, 600), geo.NewPoint(0, 600),
		}))
	}
	tick := NewGameEvent("room", EventGameTick, nil, 1, nil)

	clock.Advance(splitExtraLifetime - dropped)
	arrow.drop(solidPolygons(objects))
	for range 100 {
		clock.Advance(20 * time.Millisecond)
		arrow.Handle(tick, objects)
		if destroyed, exists := arrow.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
			if age := clock.Now().Sub(arrow.landedAt); age != splitExtraLifetime {
				t.Errorf("the arrow vanished after %v, want %v", age, splitExtraLifetime)
			}
			if grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded); grounded != wantGrounded || arrow.position().Y <= 300 {
				t.Errorf("the arrow vanished at y = %v, grounded: %v, want it fallen and grounded: %v", arrow.position().Y, grounded, wantGrounded)
			}
			return
		}
	}
	t.Errorf("the arrow is still there %v after it landed", splitExtraLifetime)
}
