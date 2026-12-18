package game_objects

import (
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

// LandedMine returns where the arrow lies if it is a mine, armed or not, and whether it is.
func (a *ArrowGameObject) LandedMine() (x, y float64, ok bool) {
	a.Mutex.RLock()
	defer a.Mutex.RUnlock()
	// One that hit a player, was caught or left the room leaves no mine
	destroyed, _ := a.State[constants.StateDestroyed].(bool)
	if a.State[constants.StateKind] != constants.ItemKindMine || a.State[constants.StateArrowGrounded] != true || destroyed {
		return 0, 0, false
	}
	return a.State[constants.StateX].(float64), a.State[constants.StateY].(float64), true
}

// updateMine moves a mine on at the end of a tick: a landed arrow becomes one, arms, and
// goes off when a living player that its shooter can harm is near it. It returns the centre
// of the mine's blast if it goes off now, and nil otherwise, and whether the arrow's state
// changed. A mine that went off or is too old is an ordinary arrow afterwards. Call it only
// if isMine.
func (a *ArrowGameObject) updateMine(roomObjects []GameObject) (center *geo.Point, changed bool) {
	x, y, landed := a.LandedMine()
	if !landed {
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

	center = geo.NewPoint(x, y)
	if len(harmablePlayersWithin(roomObjects, center, constants.MineTriggerRadiusPx, a.shooter())) > 0 {
		a.endMine()
		return center, true
	}
	armed, _ := a.GetStateValue(constants.StateArmed)
	a.SetState(constants.StateArmed, true)
	return nil, !armed.(bool)
}

// endMine makes a mine an ordinary arrow, which lies for landedLifetime from now on.
func (a *ArrowGameObject) endMine() {
	a.landedAt = a.clock.Now()
	a.setStates(map[string]interface{}{
		constants.StateKind:  "",
		constants.StateArmed: false,
	})
}
