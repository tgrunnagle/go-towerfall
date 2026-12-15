package game_objects

import (
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// blinkArrowAt returns an arrow at (x, y) that has flown no way yet, of a shooter that is far
// away.
func blinkArrowAt(t *testing.T, x, y float64) *ArrowGameObject {
	t.Helper()
	clock := simclock.NewManualClock()
	shooter := newTestPlayer(t, clock, constants.PlayerRespawnTimeSec, -5000, -5000)
	arrow := NewArrowGameObject("arrow-1", shooter, 0, 0, 1, noWrap, clock)
	arrow.SetState(constants.StateX, x)
	arrow.SetState(constants.StateY, y)
	return arrow
}

func TestBlinkArrow_BlinkPlace_Limits(t *testing.T) {
	t.Parallel()
	block := func(id string, left, top, right, bottom float64) GameObject {
		return NewBlockGameObject(id, []*geo.Point{
			geo.NewPoint(left, top), geo.NewPoint(right, top), geo.NewPoint(right, bottom), geo.NewPoint(left, bottom),
		})
	}
	corner := []GameObject{block("floor", 0, 560, 800, 580), block("wall", 600, 100, 620, 560)}
	edge := []GameObject{block("edge", -30, 200, -10, 300)}
	// A wrap on the left side only, at the distance that a map wraps at
	wrap := func(x, y float64) (float64, float64) {
		if x < -constants.RoomWrapDistancePx {
			x = constants.RoomSizePixelsX + constants.RoomWrapDistancePx
		}
		return x, y
	}
	for name, tt := range map[string]struct {
		blocks []GameObject
		x, y   float64
		want   *geo.Point
	}{
		"pushed out of a wall":  {blocks: corner, x: 599, y: 400, want: geo.NewPoint(580, 400)},
		"pushed out of a floor": {blocks: corner, x: 400, y: 559, want: geo.NewPoint(400, 540)},
		// Out of both is 19 px each way, 27 px in all
		"pushed too far":                   {blocks: corner, x: 599, y: 559},
		"pushed inside the room's edge":    {blocks: edge, x: -5, y: 250, want: geo.NewPoint(10, 250)},
		"pushed past where the room wraps": {blocks: edge, x: -35, y: 250},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			arrow := blinkArrowAt(t, tt.x, tt.y)

			got := arrow.blinkPlace(nil, constants.PlayerRadius, solidPolygons(tt.blocks), wrap)

			switch {
			case tt.want == nil && got != nil:
				t.Errorf("place (%v, %v), want none", got.X, got.Y)
			case tt.want != nil && (got == nil || *got != *tt.want):
				t.Errorf("place %+v, want %+v", got, tt.want)
			}
		})
	}
}

// Only the latest lines of the way are kept.
func TestBlinkArrow_RecordWay_KeepsTheLatest(t *testing.T) {
	t.Parallel()
	arrow := blinkArrowAt(t, 0, 100)
	const extra = 10
	for i := range maxWayLines + extra {
		arrow.recordWay(float64(i+1), 100)
		arrow.SetState(constants.StateX, float64(i+1))
	}

	if len(arrow.way) != maxWayLines {
		t.Fatalf("%d lines, want %d", len(arrow.way), maxWayLines)
	}
	if first, last := arrow.way[0].A.X, arrow.way[maxWayLines-1].B.X; first != extra || last != maxWayLines+extra {
		t.Errorf("the way goes from x = %v to %v, want from %d to %d", first, last, extra, maxWayLines+extra)
	}
}
