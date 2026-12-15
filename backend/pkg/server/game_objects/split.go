package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"

	"github.com/google/uuid"
)

// splitExtraLifetime is how long an extra arrow of a split shot lies before it vanishes.
const splitExtraLifetime = time.Duration(constants.SplitArrowExtraLifetimeSec * float64(time.Second))

// splitExtras returns the two arrows that a split shot fires beside middle, a split arrow
// that has not moved yet: the same arrow, turned by SplitArrowAngleDeg to either side, and
// without the item.
func splitExtras(middle *ArrowGameObject) []*ArrowGameObject {
	dx, _ := middle.GetStateValue(constants.StateDx)
	dy, _ := middle.GetStateValue(constants.StateDy)
	shotAt, _ := middle.GetStateValue(constants.StateLastLocUpdateTime)

	const angle = constants.SplitArrowAngleDeg * math.Pi / 180
	var extras []*ArrowGameObject
	for _, turn := range []float64{-angle, angle} {
		extra := NewArrowGameObject(uuid.New().String(), middle.SourcePlayer, 0, 0, 0, middle.wrapPosition, middle.clock)
		sin, cos := math.Sincos(turn)
		extra.SetState(constants.StateDx, dx.(float64)*cos-dy.(float64)*sin)
		extra.SetState(constants.StateDy, dx.(float64)*sin+dy.(float64)*cos)
		extra.SetState(constants.StateLastLocUpdateTime, shotAt)
		extra.extra = true
		extras = append(extras, extra)
	}
	return extras
}

// expired reports whether the arrow is an extra one of a split shot that landed
// splitExtraLifetime ago or earlier. The time goes on while a magnet moves or drops it.
func (a *ArrowGameObject) expired() bool {
	if !a.extra {
		return false
	}
	grounded, _ := a.GetStateValue(constants.StateArrowGrounded)
	return (grounded.(bool) || a.falling.Load()) && a.clock.Now().Sub(a.landedAt) >= splitExtraLifetime
}

// replaceArrow is dropArrow for the arrow that takes the place of used, one that hit the
// player. In the place of an extra arrow of a split shot lies another extra one, so that a
// hit does not make a lasting arrow out of it. In the place of a black hole arrow lies a black
// hole arrow, which opens the hole at the player.
func (p *PlayerGameObject) replaceArrow(roomID string, used *ArrowGameObject) *GameEvent {
	arrow := newDroppedArrowGameObject(uuid.New().String(), p, p.wrapPosition, p.clock)
	arrow.extra = used.extra
	if used.isBlackHole() {
		arrow.SetState(constants.StateKind, constants.ItemKindBlackHole)
	}
	return p.arrowCreated(roomID, arrow)
}
