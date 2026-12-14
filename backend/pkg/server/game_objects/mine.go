package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// mineArmTime is how long after its landing a mine ignores players.
	mineArmTime = time.Duration(constants.MineArmTimeSec * float64(time.Second))
	// mineLifetime is how long after its landing a mine is an ordinary arrow again.
	mineLifetime = time.Duration(constants.MineLifetimeSec * float64(time.Second))
)

// isMine reports whether the arrow is a mine, or will be one once it lands.
func (a *ArrowGameObject) isMine() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindMine
}

// updateMine moves a mine on at the end of a tick: a landed arrow becomes one, arms, and
// goes off when a living player is near it. It returns the centre of the mine's blast if it
// goes off now, and nil otherwise, and whether the arrow's state changed. A mine that went
// off or is too old is an ordinary arrow afterwards. Call it only if isMine.
func (a *ArrowGameObject) updateMine(roomObjects []GameObject) (center *geo.Point, changed bool) {
	// One that hit a player, was caught or left the room leaves no mine
	if destroyed, exists := a.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
		return nil, false
	}
	if grounded, _ := a.GetStateValue(constants.StateArrowGrounded); !grounded.(bool) {
		return nil, false
	}

	now := a.clock.Now()
	if a.mineSince.IsZero() {
		a.mineSince = now
	}
	age := now.Sub(a.mineSince)
	if age >= mineLifetime {
		a.endMine()
		return nil, true
	}
	if age < mineArmTime {
		return nil, false
	}

	x, _ := a.GetStateValue(constants.StateX)
	y, _ := a.GetStateValue(constants.StateY)
	center = geo.NewPoint(x.(float64), y.(float64))
	if livingPlayerWithin(roomObjects, center, constants.MineTriggerRadiusPx) {
		a.endMine()
		return center, true
	}
	armed, _ := a.GetStateValue(constants.StateArmed)
	a.SetState(constants.StateArmed, true)
	return nil, !armed.(bool)
}

// endMine makes a mine an ordinary arrow.
func (a *ArrowGameObject) endMine() {
	a.setStates(map[string]interface{}{
		constants.StateKind:  "",
		constants.StateArmed: false,
	})
}

// livingPlayerWithin reports whether the centre of a living player is at most distance
// from point.
func livingPlayerWithin(roomObjects []GameObject, point *geo.Point, distance float64) bool {
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok {
			continue
		}
		if x, y, alive := player.Location(); alive && math.Hypot(x-point.X, y-point.Y) <= distance {
			return true
		}
	}
	return false
}
