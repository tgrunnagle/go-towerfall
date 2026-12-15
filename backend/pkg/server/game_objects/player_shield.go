package game_objects

import (
	"maps"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// shieldGrace is how long after its shield popped a player cannot die.
const shieldGrace = time.Duration(constants.PlayerShieldGraceSec * float64(time.Second))

// effects returns the player items that act on the player. Never change the map: see
// clearEffects.
func (p *PlayerGameObject) effects() map[string]float64 {
	effects, _ := p.GetStateValue(constants.StateEffects)
	return effects.(map[string]float64)
}

// hasShield reports whether the player has a shield that has not popped yet.
func (p *PlayerGameObject) hasShield() bool {
	_, active := p.effects()[constants.ItemKindShield]
	return active
}

// startShield gives the player a shield, which has no time limit.
func (p *PlayerGameObject) startShield() {
	effects := maps.Clone(p.effects())
	effects[constants.ItemKindShield] = 0
	p.SetState(constants.StateEffects, effects)
}

// absorbDeath reports whether the player survives what would kill it at (x, y) at now: its
// shield pops, or the last one did so at most shieldGrace ago. It returns the events that a
// pop raises. The caller must hold eventMutex.
func (p *PlayerGameObject) absorbDeath(roomID string, x, y float64, now time.Time) (bool, []*GameEvent) {
	// Before the shield, so that the grace does not use up a new one
	if !now.After(p.shieldGraceEnd) {
		return true, nil
	}
	if !p.hasShield() {
		return false, nil
	}
	effects := maps.Clone(p.effects())
	delete(effects, constants.ItemKindShield)
	p.SetState(constants.StateEffects, effects)
	p.shieldGraceEnd = now.Add(shieldGrace)
	return true, []*GameEvent{NewGameEvent(
		roomID,
		EventShieldPopped,
		map[string]interface{}{
			"objectID": p.GetID(),
			"x":        x,
			"y":        y,
		},
		1,
		p,
	)}
}

// absorbArrow is absorbDeath for an arrow that touched the player at point, while the player
// was at (x, y). An absorbed arrow is used up as by a kill, and an ordinary one lies there
// instead, not out of the player's own count, so that no arrow is lost.
func (p *PlayerGameObject) absorbArrow(roomID string, arrow *ArrowGameObject, point *geo.Point, x, y float64, now time.Time) (bool, []*GameEvent) {
	absorbed, events := p.absorbDeath(roomID, x, y, now)
	if !absorbed {
		return false, nil
	}
	arrow.ReportCollision(p, point.X, point.Y)
	return true, append(events, p.replaceArrow(roomID, arrow))
}
