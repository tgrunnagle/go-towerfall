package game_objects

import (
	"math"
	"slices"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// maxWayLines bounds the way a blink arrow keeps, one line for each tick. An arrow can fly
// for good, down a gap that the room wraps around, and only the end of its way matters.
const maxWayLines = 500

// ResolveBlinks moves the shooter of each blink arrow that hit a player or landed on a block
// since the last call to where that happened, unless the shooter has died since it shot, also if
// it has respawned, or has left the room.
// The arrow is an ordinary one afterwards. It returns the objects it changed and the events
// that raises. The room calls it after all its objects have handled a tick and everyone who
// dies in it is dead, so the result does not depend on which of them moved first. roomObjects
// holds the room's objects in the order they entered it, which is the order in which several
// blinks are applied.
func ResolveBlinks(roomID string, roomObjects []GameObject) ([]GameObject, []*GameEvent) {
	var changed []GameObject
	var events []*GameEvent
	var solids []*geo.Polygon
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || !arrow.isBlink() {
			continue
		}
		hit := arrow.hitPlayerAt.Load()
		if hit == nil && !arrow.landedForGood() {
			continue
		}
		// The arrow stays in the room until its next tick, and blinks only once
		arrow.SetState(constants.StateKind, "")
		changed = append(changed, arrow)

		shooter, ok := arrow.SourcePlayer.(*PlayerGameObject)
		if !ok || !slices.Contains(roomObjects, GameObject(shooter)) {
			// The shooter has left the room
			continue
		}
		fromX, fromY, alive := shooter.Location()
		if !alive || shooter.deaths.Load() != arrow.shooterDeaths {
			continue
		}
		if solids == nil {
			solids = solidPolygons(roomObjects)
		}
		to := arrow.blinkPlace(hit, solids, shooter.wrapPosition)
		if to == nil {
			continue
		}
		shooter.blinkTo(to.X, to.Y)
		changed = append(changed, shooter)
		events = append(events, NewGameEvent(
			roomID,
			EventBlink,
			map[string]interface{}{
				"x1": fromX,
				"y1": fromY,
				"x2": to.X,
				"y2": to.Y,
			},
			10,
			arrow,
		))
	}
	return changed, events
}

// isBlink reports whether the arrow still has the power to move its shooter. ResolveBlinks
// takes it away once the arrow has hit a player or landed for good.
func (a *ArrowGameObject) isBlink() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindBlink
}

// recordWay adds the straight line from the arrow's stored position to (toX, toY), which it
// flies in this tick, to its way. The end is not wrapped yet.
func (a *ArrowGameObject) recordWay(toX, toY float64) {
	a.way = append(a.way, geo.NewLine(a.position(), geo.NewPoint(toX, toY)))
	if len(a.way) > maxWayLines {
		a.way = slices.Delete(a.way, 0, 1)
	}
}

// blinkPlace returns where the arrow's shooter goes. It tries hit, the centre of the player the
// arrow hit, unless it is nil, then where the arrow is, and then back along the way it flew. A
// player fits at a place if pushing it out of solids by at most BlinkArrowMaxPushPx clears it,
// and the pushed place is returned: an arrow lies closer to a surface than a player's radius. It
// returns nil if a player fits at none.
func (a *ArrowGameObject) blinkPlace(
	hit *geo.Point,
	solids []*geo.Polygon,
	wrapPosition func(float64, float64) (float64, float64),
) *geo.Point {
	// fits returns the place a player at (x, y) is stored at, or nil if it does not fit there
	fits := func(x, y float64) *geo.Point {
		x, y = wrapPosition(x, y)
		m := &playerMotion{x: x, y: y}
		if !m.pushOut(solids) || math.Hypot(m.x-x, m.y-y) > constants.BlinkArrowMaxPushPx {
			return nil
		}
		// A push past the room's edge would leave a place that no player is stored at
		if wrappedX, wrappedY := wrapPosition(m.x, m.y); wrappedX != m.x || wrappedY != m.y {
			return nil
		}
		return geo.NewPoint(m.x, m.y)
	}

	if hit != nil {
		if place := fits(hit.X, hit.Y); place != nil {
			return place
		}
	}
	end := a.position()
	if place := fits(end.X, end.Y); place != nil {
		return place
	}
	for _, line := range slices.Backward(a.way) {
		backX, backY := line.A.X-line.B.X, line.A.Y-line.B.Y
		steps := max(1, int(math.Ceil(math.Hypot(backX, backY)/constants.BlinkArrowStepPx)))
		for step := range steps + 1 {
			part := float64(step) / float64(steps)
			if place := fits(line.B.X+part*backX, line.B.Y+part*backY); place != nil {
				return place
			}
		}
	}
	return nil
}

// blinkTo puts the player at (x, y), where its blink arrow took it. It stops there, and keeps
// its air moves and the keys it holds.
func (p *PlayerGameObject) blinkTo(x, y float64) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	p.setStates(map[string]interface{}{
		constants.StateX:  x,
		constants.StateY:  y,
		constants.StateDx: 0.0,
		constants.StateDy: 0.0,
	})
	p.dashing = false
	p.kicking = false
	// The next tick finds out whether there is ground here
	p.onGround = false
	// A blink is not a fall, so the next stomp check must skip the player
	p.stompCheck = nil
	// Nor is it the way a black hole pulled it
	p.dropPull()
}
