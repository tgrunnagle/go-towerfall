package game_objects

import (
	"math"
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
// The room calls it after the blinks of a tick, when everyone who dies in it is dead.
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
		shooter := arrow.livingShooter(roomObjects)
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

// waitToReturn handles a tick at now of a landed recall arrow. recallDelay after it landed the
// arrow takes off: left says so, and the rest of the tick is for its flight. One that nobody
// calls back any more is an ordinary arrow. changed says whether the arrow's state changed.
func (a *ArrowGameObject) waitToReturn(now time.Time, roomObjects []GameObject) (left, changed bool) {
	if a.livingShooter(roomObjects) == nil {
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
// now or the end of its return, whichever is first, and returns the way it flew, if any. It
// ignores the room wrap: the way is never the shorter one around the edge.
//
// over says that the return has ended by now: after recallReturnTime, or as soon as there is no
// shooter to return to, which moves returnEnd to that moment. From then on the arrow flies like
// a ghost arrow whose time is up (see passesBlocksUntil). One that has reached its shooter is
// not over.
func (a *ArrowGameObject) flyBack(now time.Time, roomObjects []GameObject) (legs []flightLeg, over bool) {
	stored, _ := a.GetStateValue(constants.StateLastLocUpdateTime)
	from := stored.(time.Time)
	start := a.position()

	shooter := a.livingShooter(roomObjects)
	if shooter == nil {
		if from.Before(a.returnEnd) {
			a.returnEnd = from
		}
		return nil, true
	}
	if a.backAtShooter {
		// It has waited for the players that it passed
		a.handBack = true
		a.SetState(constants.StateLastLocUpdateTime, now)
		return nil, false
	}
	over = !now.Before(a.returnEnd)
	until := now
	if over {
		until = a.returnEnd
	}
	if !from.Before(until) {
		return nil, over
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
	if left := distance - shooter.radius() - constants.ArrowLengthPx; left <= move {
		move = math.Max(0, left)
		a.backAtShooter = true
		over = false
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
	return []flightLeg{{line: geo.NewLine(start, end)}}, over
}

// takeBack gives the player its recall arrow back. One that has PlayerMaxArrows already gets
// none: the arrow then lies where the player is, as an ordinary one.
func (p *PlayerGameObject) takeBack(arrow *ArrowGameObject) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	if arrowCount, _ := p.GetStateValue(constants.StateArrowCount); arrowCount.(int) < constants.PlayerMaxArrows {
		p.SetState(constants.StateArrowCount, arrowCount.(int)+1)
		// Where the arrow is, not the player: everybody gets this, also while a cloak hides the player
		at := arrow.position()
		arrow.ReportCollision(p, at.X, at.Y)
		return
	}
	x, y, _ := p.Location()
	arrow.landedAt = arrow.clock.Now()
	// It lies at the player's centre, not where its flight ended
	arrow.landDir = nil
	arrow.setStates(map[string]interface{}{
		constants.StateKind:          "",
		constants.StateArrowGrounded: true,
		constants.StateX:             x,
		constants.StateY:             y,
		constants.StateDx:            0.0,
		constants.StateDy:            0.0,
	})
}
