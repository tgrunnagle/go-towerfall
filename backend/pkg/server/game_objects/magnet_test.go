package game_objects

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// An extra arrow of a split shot vanishes splitExtraLifetime after it landed, also if a magnet
// moved and dropped it in between.
func TestArrowDrop_ExtraArrow_KeepsItsTime(t *testing.T) {
	t.Parallel()
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, 400, 300)
	noWrap := func(x, y float64) (float64, float64) { return x, y }
	arrow := newDroppedArrowGameObject("arrow", shooter, noWrap, clock)
	arrow.extra = true
	ground := NewBlockGameObject("ground", []*geo.Point{
		geo.NewPoint(0, 500), geo.NewPoint(800, 500), geo.NewPoint(800, 600), geo.NewPoint(0, 600),
	})
	objects := []GameObject{ground, arrow}
	tick := NewGameEvent("room", EventGameTick, nil, 1, nil)

	clock.Advance(splitExtraLifetime - 2*time.Second)
	arrow.drop(solidPolygons(objects))
	for range 100 {
		clock.Advance(20 * time.Millisecond)
		arrow.Handle(tick, objects)
		if destroyed, exists := arrow.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
			if age := clock.Now().Sub(arrow.landedAt); age != splitExtraLifetime {
				t.Errorf("the arrow vanished after %v, want %v", age, splitExtraLifetime)
			}
			if y := arrow.position().Y; y <= 300 || y >= 500 {
				t.Errorf("the arrow vanished at y = %v, want it fallen to the ground at 500", y)
			}
			return
		}
	}
	t.Errorf("the arrow still lies there %v after it landed", splitExtraLifetime)
}
