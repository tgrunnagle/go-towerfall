package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// wallJumpLock is how long after a wall jump the player cannot steer.
const wallJumpLock = time.Duration(constants.PlayerWallJumpLockSec*1000) * time.Millisecond

// wallSide is the side of the player that a wall is on.
type wallSide int

const (
	wallLeft  wallSide = -1
	noWall    wallSide = 0
	wallRight wallSide = 1
)

// jump makes the player jump at now: off a wall it can kick off, or else straight up if
// it has an air move left. Either ends a dash.
func (m *playerMotion) jump(now time.Time) {
	const jumpSpeed = constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
	if side := m.kickableWall(); side != noWall {
		m.dashing = false
		m.dx = -float64(side) * constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
		m.dy = -jumpSpeed
		// One air move is left, or two with feather boots, also for a player that was committed
		m.jumpCount = constants.PlayerMaxJumps - 1
		m.kicking = true
		m.kickEnd = now.Add(wallJumpLock)
		m.lastWall = side
		return
	}
	if m.committed() {
		return
	}
	if m.dashing {
		m.endDash()
	}
	m.dy = -jumpSpeed
	m.jumpCount++
	if m.kicking && !m.committed() {
		// Feather boots leave an air move, so the jump gives the steering back
		m.endKick()
	}
	m.kicking = false
}

// kickableWall returns the side of the wall that a jump now kicks off, or noWall if it is
// a plain jump. The side of the last kick does not count, and of two others the nearer
// one does, or the left one on a tie.
func (m *playerMotion) kickableWall() wallSide {
	if m.resting() {
		return noWall
	}
	leftGap, left := wallGap(m.x, m.y, wallLeft, m.solids)
	rightGap, right := wallGap(m.x, m.y, wallRight, m.solids)
	left = left && m.lastWall != wallLeft
	right = right && m.lastWall != wallRight
	switch {
	case left && (!right || leftGap <= rightGap+contactSlopPx):
		return wallLeft
	case right:
		return wallRight
	default:
		return noWall
	}
}

// wallGap returns the horizontal gap between a player centered at (x, y) and the nearest
// of solids on that side of it, and whether one is within reach.
func wallGap(x, y float64, side wallSide, solids []*geo.Polygon) (gap float64, inReach bool) {
	const reach = constants.PlayerWallJumpReachPx
	gap = reach
	for _, solid := range solids {
		// A player moved by its reach touches exactly the walls within it, and is pushed
		// back by what the gap leaves of the reach
		c := findContact(x+float64(side)*reach, y, solid)
		if c == nil || c.axisX != -float64(side) {
			continue
		}
		inReach = true
		gap = min(gap, reach-math.Abs(c.pushX))
	}
	return gap, inReach
}

// endKick lets a player that kicked off a wall steer again: it follows its held keys.
func (m *playerMotion) endKick() {
	m.kicking = false
	m.dx = m.walkDx
}
