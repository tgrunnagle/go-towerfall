package game_objects

import (
	"math"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// ResolveBlasts sets off the bomb arrows that landed on a block or hit a player since the
// last call, and the mines that a player came near. Each blast kills every living player
// whose centre is within the blast radius, through walls too, unless a shield saves it.
// It also arms mines, and ends those whose time is up. It returns the objects it changed and
// the events that raises. The room calls it after all its objects have handled a tick, so the
// result does not depend on which of them moved first. roomObjects holds the room's objects
// in the order they entered it: of two blasts that reach the same player, the one of the
// first arrow gets the kill.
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
		// The player that the arrow hit is dead already, unless its shield saved it: then the
		// blast cannot kill it either
		blasted, blastEvents := blast(roomID, roomObjects, center, arrow.SourcePlayer.GetID(), arrow.shooter(), arrow)
		changed = append(changed, blasted...)
		events = append(events, blastEvents...)
	}
	return changed, events
}

// blast kills every living player whose centre is within the blast radius of center, unless a
// shield saves it or it is a teammate of killer, which is the player killerID, or nil if the
// blast has no player as its source. The kills are those of the player killerID. It returns the players in reach and the
// events that raises, first the explosion, whose source is source.
func blast(roomID string, roomObjects []GameObject, center *geo.Point, killerID string, killer *PlayerGameObject, source GameObject) ([]GameObject, []*GameEvent) {
	events := []*GameEvent{NewGameEvent(
		roomID,
		EventExplosion,
		map[string]interface{}{
			"x":      center.X,
			"y":      center.Y,
			"radius": constants.BombBlastRadiusPx,
		},
		10,
		source,
	)}
	var reached []GameObject
	for _, player := range harmablePlayersWithin(roomObjects, center, constants.BombBlastRadiusPx, killer) {
		_, deathEvents := player.dieAndDropArrow(roomID, killerID, "")
		events = append(events, deathEvents...)
		reached = append(reached, player)
	}
	return reached, events
}

// harmablePlayersWithin returns the living players that attacker can harm and whose centre is at
// most distance from point, in the order of roomObjects.
func harmablePlayersWithin(roomObjects []GameObject, point *geo.Point, distance float64, attacker *PlayerGameObject) []*PlayerGameObject {
	var players []*PlayerGameObject
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok || !CanHarm(attacker, player) {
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
		if !a.landedForGood() {
			return nil
		}
		x, _ := a.GetStateValue(constants.StateX)
		y, _ := a.GetStateValue(constants.StateY)
		center = geo.NewPoint(x.(float64), y.(float64))
	}
	a.SetState(constants.StateKind, "")
	return center
}
