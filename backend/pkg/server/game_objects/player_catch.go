package game_objects

import (
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// catchWindow is how long after the press the player catches arrows that touch it.
	catchWindow = time.Duration(constants.PlayerCatchWindowSec*1000) * time.Millisecond
	// catchCooldownMs is the length of the catch cooldown from the press, in milliseconds.
	catchCooldownMs = int64(constants.PlayerCatchCooldownSec * 1000)
)

// startCatch opens the catch window at now, unless one is open or a catch cooldown is
// active. It reports whether it did. The cooldown of a miss starts with the window, and
// a catch ends it.
func (p *PlayerGameObject) startCatch(now time.Time) bool {
	nowMs := now.UnixMilli()
	cooldownUntil, _ := p.GetStateValue(constants.StateCatchCooldownUntil)
	if p.catchOpen(now) || float64(nowMs) < cooldownUntil.(float64) {
		return false
	}
	p.catching = true
	p.catchEnd = now.Add(catchWindow)
	p.SetState(constants.StateCatchCooldownUntil, float64(nowMs+catchCooldownMs))
	return true
}

// catchOpen reports whether the catch window is open at now, its end time included.
func (p *PlayerGameObject) catchOpen(now time.Time) bool {
	return p.catching && !now.After(p.catchEnd)
}

// catchArrow uses up an arrow that touched the player at point during the catch window:
// the player keeps it if it has room, and takes over the arrow's item, whether it kept the
// arrow or not, unless it holds one already. The window stays open, and will leave no cooldown.
func (p *PlayerGameObject) catchArrow(roomID string, arrow *ArrowGameObject, point *geo.Point, now time.Time) *GameEvent {
	arrow.ReportCollision(p, point.X, point.Y)
	p.actionCounts.Catches++
	if arrowCount, exists := p.GetStateValue(constants.StateArrowCount); exists && arrowCount.(int) < constants.PlayerMaxArrows {
		p.SetState(constants.StateArrowCount, arrowCount.(int)+1)
	}
	if p.heldItem() == "" {
		kind, _ := arrow.GetStateValue(constants.StateKind)
		p.SetState(constants.StateItem, kind)
	}
	p.SetState(constants.StateCatchCooldownUntil, float64(now.UnixMilli()))
	return NewGameEvent(
		roomID,
		EventArrowCaught,
		map[string]interface{}{
			"objectID": p.GetID(),
			"x":        point.X,
			"y":        point.Y,
		},
		1,
		p,
	)
}

// clearCatch ends the catch window and the catch cooldown.
func (p *PlayerGameObject) clearCatch() {
	p.catching = false
	p.SetState(constants.StateCatchCooldownUntil, float64(p.clock.Now().UnixMilli()))
}
