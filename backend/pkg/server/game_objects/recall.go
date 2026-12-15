package game_objects

import (
	"math"
	"slices"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// recallDelay is how long after its landing a recall arrow flies back.
	recallDelay = time.Duration(constants.RecallArrowDelaySec * float64(time.Second))
	// recallReturnTime is the longest that a recall arrow flies back.
	recallReturnTime = time.Duration(constants.RecallArrowReturnSec * float64(time.Second))
)

// ResolveRecalls gives each recall arrow that got back to its shooter to that player. One with
// no room for it finds it at its feet, as an ordinary arrow. It returns the objects it changed.
// The room calls it last after a tick, when everyone who dies in it is dead.
//
// An arrow that reached its shooter waits there for one tick: a player that it passed on its
// way, and that handles a tick before the arrow, is hit first.
func ResolveRecalls(roomObjects []GameObject) []GameObject {
	var changed []GameObject
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || !arrow.isRecall() || !arrow.handBack {
			continue
		}
		// One that hit or was caught by somebody else in the meantime
		if destroyed, exists := arrow.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
			continue
		}
		shooter := arrow.recallingShooter(roomObjects)
		if shooter == nil {
			// The arrow's next tick ends its return
			continue
		}
		shooter.takeBack(arrow)
		changed = append(changed, arrow, shooter)
	}
	return changed
}

// isRecall reports whether the arrow flies back to its shooter, or will once it has landed.
func (a *ArrowGameObject) isRecall() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindRecall
}

// isReturning reports whether the arrow is a recall arrow that has left the place where it
// landed, and has not turned ordinary since.
func (a *ArrowGameObject) isReturning() bool {
	return !a.returnEnd.IsZero() && a.isRecall()
}

// recallingShooter returns the player that the arrow flies back to, or nil if there is none:
// the shooter has died since it shot, also if it has respawned, or has left the room.
func (a *ArrowGameObject) recallingShooter(roomObjects []GameObject) *PlayerGameObject {
	shooter, ok := a.SourcePlayer.(*PlayerGameObject)
	if !ok || !slices.Contains(roomObjects, GameObject(shooter)) {
		return nil
	}
	if _, _, alive := shooter.Location(); !alive || shooter.deaths.Load() != a.shooterDeaths {
		return nil
	}
	return shooter
}

// waitToReturn handles a tick at now of a landed recall arrow. recallDelay after it landed the
// arrow takes off: left says so, and the rest of the tick is for its flight. One that nobody
// calls back any more is an ordinary arrow. changed says whether the arrow's state changed.
func (a *ArrowGameObject) waitToReturn(now time.Time, roomObjects []GameObject) (left, changed bool) {
	if a.recallingShooter(roomObjects) == nil {
		a.SetState(constants.StateKind, "")
		return false, true
	}
	leavesAt := a.landedAt.Add(recallDelay)
	if now.Before(leavesAt) {
		return false, false
	}
	a.returnEnd = leavesAt.Add(recallReturnTime)
	a.setStates(map[string]interface{}{
		constants.StateArrowGrounded:     false,
		constants.StateLastLocUpdateTime: leavesAt,
	})
	return true, true
}

// flyBack moves a returning recall arrow straight towards its shooter, through blocks, until
// now or the end of its return, whichever is first, and returns the way it flew, if any. It ignores the
// room wrap: the way is never the shorter one around the edge. The return ends after
// recallReturnTime, or as soon as there is no shooter to return to. From then on the arrow
// flies like a ghost arrow whose time is up (see passesBlocksUntil).
func (a *ArrowGameObject) flyBack(now time.Time, roomObjects []GameObject) []flightLeg {
	stored, _ := a.GetStateValue(constants.StateLastLocUpdateTime)
	from := stored.(time.Time)
	start := a.position()

	shooter := a.recallingShooter(roomObjects)
	if shooter == nil {
		a.backAtShooter, a.handBack = false, false
		if from.Before(a.returnEnd) {
			a.returnEnd = from
		}
		return nil
	}
	if a.backAtShooter {
		// It has waited for the players that it passed
		a.handBack = true
		a.SetState(constants.StateLastLocUpdateTime, now)
		return nil
	}
	until := now
	if a.returnEnd.Before(now) {
		until = a.returnEnd
	}
	if !from.Before(until) {
		return nil
	}

	const speed = constants.RecallArrowSpeedMetersPerSec * constants.PxPerMeter
	toX, toY, _ := shooter.Location()
	offX, offY := toX-start.X, toY-start.Y
	distance := math.Hypot(offX, offY)
	dirX, dirY := 0.0, 0.0
	if distance > 0 {
		dirX, dirY = offX/distance, offY/distance
	}
	move := speed * until.Sub(from).Seconds()
	// Its tip touches the shooter before the arrow's own position is there
	if left := distance - constants.PlayerRadius - constants.ArrowLengthPx; left <= move {
		move = math.Max(0, left)
		a.backAtShooter = true
		until = now
	}
	end := geo.NewPoint(start.X+move*dirX, start.Y+move*dirY)
	a.setStates(map[string]interface{}{
		constants.StateX:                 end.X,
		constants.StateY:                 end.Y,
		constants.StateDx:                speed * dirX,
		constants.StateDy:                speed * dirY,
		constants.StateLastLocUpdateTime: until,
	})
	return []flightLeg{{line: geo.NewLine(start, end)}}
}

// takeBack gives the player its recall arrow back. One that has PlayerMaxArrows already gets
// none: the arrow then lies where the player is, as an ordinary one.
func (p *PlayerGameObject) takeBack(arrow *ArrowGameObject) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	x, y, _ := p.Location()
	if arrowCount, _ := p.GetStateValue(constants.StateArrowCount); arrowCount.(int) < constants.PlayerMaxArrows {
		p.SetState(constants.StateArrowCount, arrowCount.(int)+1)
		arrow.ReportCollision(p, x, y)
		return
	}
	arrow.landedAt = arrow.clock.Now()
	arrow.setStates(map[string]interface{}{
		constants.StateKind:          "",
		constants.StateArrowGrounded: true,
		constants.StateX:             x,
		constants.StateY:             y,
		constants.StateDx:            0.0,
		constants.StateDy:            0.0,
	})
}
