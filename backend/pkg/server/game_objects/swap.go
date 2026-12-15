package game_objects

import (
	"slices"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// ResolveSwaps trades the places of the shooter and the target of each swap arrow that hit a
// player since the last call, and makes those that landed on a block ordinary arrows. It
// returns the objects it changed and the events that raises. The room calls it after all its
// objects have handled a tick and everyone who dies in it is dead, so the result does not
// depend on which of them moved first. roomObjects holds the room's objects in the order they
// entered it, which is the order in which several swaps are applied.
func ResolveSwaps(roomID string, roomObjects []GameObject) ([]GameObject, []*GameEvent) {
	var changed []GameObject
	var events []*GameEvent
	var solids []*geo.Polygon
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || !arrow.isSwap() {
			continue
		}
		target := arrow.swapTarget.Load()
		if target == nil {
			if arrow.landedForGood() {
				arrow.SetState(constants.StateKind, "")
				changed = append(changed, arrow)
			}
			continue
		}
		// The arrow stays in the room until its next tick, and swaps only once
		arrow.SetState(constants.StateKind, "")

		shooter, ok := arrow.SourcePlayer.(*PlayerGameObject)
		if !ok || !slices.Contains(roomObjects, GameObject(shooter)) {
			// The shooter has left the room
			continue
		}
		shooterX, shooterY, shooterAlive := shooter.Location()
		targetX, targetY, targetAlive := target.Location()
		if !shooterAlive || !targetAlive {
			continue
		}
		if solids == nil {
			solids = solidPolygons(roomObjects)
		}
		shooterCircle := geo.NewCircle(geo.NewPoint(shooterX, shooterY), shooter.radius())
		targetCircle := geo.NewCircle(geo.NewPoint(targetX, targetY), target.radius())
		shooter.swapTo(targetCircle, solids)
		target.swapTo(shooterCircle, solids)
		changed = append(changed, shooter, target)
		events = append(events, NewGameEvent(
			roomID,
			EventSwap,
			map[string]interface{}{
				"x1": shooterX,
				"y1": shooterY,
				"x2": targetX,
				"y2": targetY,
			},
			10,
			arrow,
		))
	}
	return changed, events
}

// isSwap reports whether the arrow still has the power to swap. ResolveSwaps takes it away once
// the arrow has hit a player or landed for good.
func (a *ArrowGameObject) isSwap() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindSwap
}

// hitBySwapArrow uses up a swap arrow that hit the player at point. It returns the event that
// puts an ordinary arrow in its place. ResolveSwaps does the swap. The caller must hold
// eventMutex.
func (p *PlayerGameObject) hitBySwapArrow(roomID string, arrow *ArrowGameObject, point *geo.Point) *GameEvent {
	arrow.ReportCollision(p, point.X, point.Y)
	arrow.swapTarget.Store(p)
	return p.dropArrow(roomID)
}

// swapTo puts the player where other, the circle of another player, was. It keeps its velocity,
// its keys and its air moves. If one of the two is a giant the player's feet go where the other's
// were, and a giant that does not fit there among solids shrinks, until it does.
func (p *PlayerGameObject) swapTo(other *geo.Circle, solids []*geo.Polygon) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	x, radius := other.C.X, p.radius()
	y := other.C.Y + other.R - radius
	if radius != other.R && !p.fits(x, y, radius, solids) {
		// Inside the other's circle, at its centre, a player of the normal size always fits
		y = other.C.Y
		radius = constants.PlayerRadius
	}
	p.setStates(map[string]interface{}{
		constants.StateX:      x,
		constants.StateY:      y,
		constants.StateRadius: radius,
	})
	// The next tick finds out whether there is ground here
	p.onGround = false
	// A swap is not a fall, so the next stomp check must skip the player, and a wrap
	// before it is not part of a loop through the room
	p.stompCheck = nil
	p.lastWrap = noWrapYet
	// Nor is it the way a black hole pulled it
	p.dropPull()
}
