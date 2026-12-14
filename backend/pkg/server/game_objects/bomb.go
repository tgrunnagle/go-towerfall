package game_objects

import (
	"math"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// ResolveBlasts sets off the bomb arrows that landed on a block or hit a player since the
// last call, and the mines that a player came near. Each blast kills every living player
// whose centre is within the blast radius, through walls too. It also arms mines, and ends
// those whose time is up. It returns the objects it changed and the events that raises. The
// room calls it after all its objects have handled a tick, so the result does not depend on
// which of them moved first. roomObjects holds the room's objects in the order they entered
// it: of two blasts that reach the same player, the one of the first arrow gets the kill.
func ResolveBlasts(roomID string, roomObjects []GameObject) ([]GameObject, []*GameEvent) {
	var changed []GameObject
	var events []*GameEvent
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok {
			continue
		}
		var center *geo.Point
		var arrowChanged bool
		if arrow.isMine() {
			center, arrowChanged = arrow.updateMine(roomObjects)
		} else {
			center = arrow.explode()
			arrowChanged = center != nil
		}
		if arrowChanged {
			changed = append(changed, arrow)
		}
		if center == nil {
			continue
		}
		events = append(events, NewGameEvent(
			roomID,
			EventExplosion,
			map[string]interface{}{
				"x":      center.X,
				"y":      center.Y,
				"radius": constants.BombBlastRadiusPx,
			},
			10,
			arrow,
		))

		// The player that the arrow hit is dead already
		for _, player := range livingPlayersWithin(roomObjects, center, constants.BombBlastRadiusPx) {
			events = append(events, player.dieAndDropArrow(roomID, arrow.SourcePlayer.GetID())...)
			changed = append(changed, player)
		}
	}
	return changed, events
}

// livingPlayersWithin returns the living players whose centre is at most distance from
// point, in the order of roomObjects.
func livingPlayersWithin(roomObjects []GameObject, point *geo.Point, distance float64) []*PlayerGameObject {
	var players []*PlayerGameObject
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok {
			continue
		}
		if x, y, alive := player.Location(); alive && math.Hypot(x-point.X, y-point.Y) <= distance {
			players = append(players, player)
		}
	}
	return players
}

// isBomb reports whether the arrow is a bomb arrow that has not exploded yet.
func (a *ArrowGameObject) isBomb() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindBomb
}

// explode returns the centre of the arrow's blast if it is a bomb arrow that goes off now,
// and nil otherwise. The arrow is an ordinary one afterwards.
func (a *ArrowGameObject) explode() *geo.Point {
	if !a.isBomb() {
		return nil
	}
	center := a.hitPlayerAt.Load()
	if center == nil {
		// One that was caught or left the room does not explode
		if destroyed, exists := a.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
			return nil
		}
		if grounded, _ := a.GetStateValue(constants.StateArrowGrounded); !grounded.(bool) {
			return nil
		}
		// Players that handle a tick before the arrow see a long move one tick later.
		// Until then it can still hit one of them, or be caught
		if a.longMove.Load() != nil {
			return nil
		}
		x, _ := a.GetStateValue(constants.StateX)
		y, _ := a.GetStateValue(constants.StateY)
		center = geo.NewPoint(x.(float64), y.(float64))
	}
	a.SetState(constants.StateKind, "")
	return center
}
