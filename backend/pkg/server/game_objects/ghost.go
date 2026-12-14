package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// ghostDuration is how long after the shot a ghost arrow passes through blocks.
const ghostDuration = time.Duration(constants.GhostArrowDurationSec * float64(time.Second))

// isGhost reports whether the arrow still passes through blocks.
func (a *ArrowGameObject) isGhost() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindGhost
}

// flyGhost returns where a ghost arrow is at now, on its way to (nextX, nextY), where its
// velocity becomes (nextDx, nextDy). It does not change the arrow.
//
// Blocks do not stop it. ghostDuration after the shot it turns solid, at the first place on
// its way where it touches no block, and from there on a block stops it as any arrow: solid
// reports that it turned, and landed that a block stopped it since. The way is checked in
// steps of at most the arrow's length, as in sweepTo.
func (a *ArrowGameObject) flyGhost(now time.Time, nextX, nextY, nextDx, nextDy float64, roomObjects []GameObject) (x, y float64, solid, landed bool) {
	start := a.position()
	lastUpdate, _ := a.GetStateValue(constants.StateLastLocUpdateTime)
	expiry := a.CreatedAt.Add(ghostDuration)
	if now.Before(expiry) {
		return nextX, nextY, false, false
	}
	// The part of the tick's way at which the time is up
	from := 0.0
	if elapsed := now.Sub(lastUpdate.(time.Time)); elapsed > 0 {
		from = math.Max(0, float64(expiry.Sub(lastUpdate.(time.Time)))/float64(elapsed))
	}

	moveX, moveY := nextX-start.X, nextY-start.Y
	solids := solidPolygons(roomObjects)
	steps := max(1, int(math.Ceil((1-from)*math.Hypot(moveX, moveY)/constants.ArrowLengthPx)))
	for step := 0; step <= steps; step++ {
		part := from + (1-from)*float64(step)/float64(steps)
		x, y = start.X+part*moveX, start.Y+part*moveY
		// Before the end it points along its way, at the end along its next velocity
		dirX, dirY := moveX, moveY
		if step == steps {
			x, y, dirX, dirY = nextX, nextY, nextDx, nextDy
		}
		if solid && isPastDestroyDistance(x, y) {
			return x, y, true, false
		}
		shape := a.getBoundingShapeFor(x, y, dirX, dirY)
		switch {
		case !solid:
			solid = !touchesAny(shape, solids) && !endInsideAny(shape, solids)
		case touchesAny(shape, solids):
			return x, y, true, true
		}
	}
	return nextX, nextY, solid, false
}

// endInsideAny reports whether shape, an arrow's, has an end inside one of solids. An arrow
// wholly inside a block crosses none of its sides.
func endInsideAny(shape geo.Shape, solids []*geo.Polygon) bool {
	switch s := shape.(type) {
	case *geo.Line:
		return insideAny(s.A, solids) || insideAny(s.B, solids)
	case *geo.Circle:
		return insideAny(s.C, solids)
	}
	return false
}
