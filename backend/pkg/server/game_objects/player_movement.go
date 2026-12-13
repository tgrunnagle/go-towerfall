package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// maxMoveStepPx bounds each step of a player's movement. It is below the player's
	// radius, so a step from a free position cannot put the player's center inside a solid.
	maxMoveStepPx = constants.PlayerRadius / 2
	// maxWrapPushPx is the furthest a player is pushed to fit in after a room wrap.
	// A wrap that needs more is blocked.
	maxWrapPushPx = constants.PlayerRadius / 2
	// maxPushOuts bounds the push-outs of one step (a corner needs one per block).
	maxPushOuts = 8
	// contactSlopPx is how close to a solid still counts as touching it, so that a
	// player resting flush against a surface stays in contact with it.
	contactSlopPx = 1e-6
)

// contact is one touch between the player and a solid object.
type contact struct {
	point *geo.Point
	// pushX and pushY move the player just clear of the solid
	pushX, pushY float64
	depth        float64
	// Unit axis direction from the solid to the player, or (0, 0) for a corner
	// contact that is not close to either axis
	axisX, axisY float64
}

// playerMotion is a player's position and velocity while it is being moved.
type playerMotion struct {
	x, y, dx, dy float64
	// startX and startY are the position the motion began at
	startX, startY float64
	onGround       bool
	jumpCount      int
	solids         []*geo.Polygon
	// hits holds the contact points that stopped the player on an axis
	hits []*geo.Point
}

// solidPolygons returns the shapes of the solid objects among objects.
func solidPolygons(objects []GameObject) []*geo.Polygon {
	var solids []*geo.Polygon
	for _, obj := range objects {
		if isSolid, exists := obj.GetProperty(GameObjectPropertyIsSolid); !exists || !isSolid.(bool) {
			continue
		}
		if polygon, ok := obj.GetBoundingShape().(*geo.Polygon); ok {
			solids = append(solids, polygon)
		}
	}
	return solids
}

// findContact returns the player's contact with solid when centered at (x, y), or
// nil if they do not touch.
func findContact(x, y float64, solid *geo.Polygon) *contact {
	const radius = constants.PlayerRadius
	center := geo.NewPoint(x, y)
	nearest := solid.NearestBoundaryPoint(center)
	offX, offY := x-nearest.X, y-nearest.Y
	dist := math.Hypot(offX, offY)
	inside := solid.Contains(center)
	if !inside && dist > radius+contactSlopPx {
		return nil
	}
	if dist == 0 {
		// Centered exactly on the boundary: no direction to push in, so go up
		return &contact{point: nearest, pushY: -radius, depth: radius, axisY: -1}
	}

	normX, normY := offX/dist, offY/dist
	if inside {
		// The way out is through the nearest boundary point
		normX, normY = -normX, -normY
		dist = -dist
	}
	c := &contact{point: nearest, depth: radius - dist}

	// Close to an axis, push along that axis only, so that a player standing on the
	// edge of a platform keeps its footing instead of sliding off.
	axisLimit := math.Cos(constants.CollisionAngleThreshold)
	switch {
	case math.Abs(normX) > axisLimit:
		c.axisX = math.Copysign(1, normX)
		c.pushX = c.axisX * axisPush(dist, normX, offY)
	case math.Abs(normY) > axisLimit:
		c.axisY = math.Copysign(1, normY)
		c.pushY = c.axisY * axisPush(dist, normY, offX)
	default:
		c.pushX = normX * math.Max(0, c.depth)
		c.pushY = normY * math.Max(0, c.depth)
	}
	return c
}

// axisPush returns how far the player must move along an axis to be one radius from
// a contact point that is signedDist away, where norm is the contact normal's
// component on that axis and cross is the offset on the other axis.
func axisPush(signedDist, norm, cross float64) float64 {
	const radius = constants.PlayerRadius
	clearance := math.Sqrt(math.Max(0, radius*radius-cross*cross))
	return math.Max(0, clearance-signedDist*math.Abs(norm))
}

// pushOut moves the player out of the solids it overlaps, deepest first, and
// cancels its velocity into each surface it touches. It reports whether the player
// ended up clear of every solid.
func (m *playerMotion) pushOut(solids []*geo.Polygon) bool {
	for range maxPushOuts {
		var deepest *contact
		for _, solid := range solids {
			c := findContact(m.x, m.y, solid)
			if c == nil {
				continue
			}
			m.touch(c)
			if c.depth > contactSlopPx && (deepest == nil || c.depth > deepest.depth) {
				deepest = c
			}
		}
		if deepest == nil {
			return true
		}
		m.x += deepest.pushX
		m.y += deepest.pushY
	}
	return !overlapsAny(m.x, m.y, solids)
}

// touch applies a contact to the player's velocity.
func (m *playerMotion) touch(c *contact) {
	stopped := false
	if m.dx*c.axisX < 0 {
		m.dx = 0
		stopped = true
	}
	// A player already moving up is leaving the ground, not standing on it
	if c.axisY < 0 && m.dy >= 0 {
		m.onGround = true
	}
	if m.dy*c.axisY < 0 {
		m.dy = 0
		// Gravity presses a resting player into the ground on every tick; only a
		// contact with some depth is a hit
		stopped = stopped || c.depth > contactSlopPx
	}
	if stopped {
		m.hits = append(m.hits, c.point)
	}
}

// overlapsAny reports whether a player centered at (x, y) overlaps any of solids.
func overlapsAny(x, y float64, solids []*geo.Polygon) bool {
	for _, solid := range solids {
		if c := findContact(x, y, solid); c != nil && c.depth > contactSlopPx {
			return true
		}
	}
	return false
}

// moveTo moves the player to now, stopping at the solid objects among roomObjects.
// It reads the player's state but does not change it.
func (p *PlayerGameObject) moveTo(now time.Time, roomObjects []GameObject) (*playerMotion, error) {
	targetX, targetY, dx, dy, err := GetExtrapolatedPosition(p, now)
	if err != nil {
		return nil, err
	}
	// GetExtrapolatedPosition has checked that x and y exist
	startX, _ := p.GetStateValue(constants.StateX)
	startY, _ := p.GetStateValue(constants.StateY)
	jumpCount, _ := p.GetStateValue(constants.StateJumpCount)
	solids := solidPolygons(roomObjects)
	m := &playerMotion{
		x: startX.(float64), y: startY.(float64), dx: dx, dy: dy,
		startX: startX.(float64), startY: startY.(float64),
		jumpCount: jumpCount.(int),
		solids:    solids,
	}

	moveX, moveY := targetX-m.x, targetY-m.y
	steps := max(1, int(math.Ceil(math.Hypot(moveX, moveY)/maxMoveStepPx)))
	stepX, stepY := moveX/float64(steps), moveY/float64(steps)
	for range steps {
		prevX, prevY := m.x, m.y
		m.x += stepX
		m.y += stepY
		if !m.pushOut(solids) && !overlapsAny(prevX, prevY, solids) {
			// Nowhere to go: stay at the last free position
			m.x, m.y = prevX, prevY
			break
		}
		// Once stopped on an axis, the rest of the movement on it is dropped
		if m.dx == 0 {
			stepX = 0
		}
		if m.dy == 0 {
			stepY = 0
		}
		if stepX == 0 && stepY == 0 {
			break
		}
	}
	return m, nil
}

// wrap applies the room wrap to the player. A wrap that would land inside a solid
// is blocked: the player goes back to its starting coordinate on the wrapped axis and
// stops on it, as if the wrap line were a wall there. Every stored position must have
// been wrapped, or that starting coordinate could itself be past the wrap line and
// the player would hang there.
func (p *PlayerGameObject) wrap(m *playerMotion) {
	wrappedX, wrappedY := p.wrapPosition(m.x, m.y)
	if wrappedX == m.x && wrappedY == m.y {
		return
	}

	landed := *m
	landed.x, landed.y = wrappedX, wrappedY
	if landed.pushOut(m.solids) && math.Hypot(landed.x-wrappedX, landed.y-wrappedY) <= maxWrapPushPx {
		*m = landed
		return
	}

	if wrappedX != m.x {
		m.x = m.startX
		m.dx = 0
	}
	if wrappedY != m.y {
		m.y = m.startY
		m.dy = 0
	}
	m.pushOut(m.solids)
}

// settle finishes a move: it wraps the player and, if it touched the ground, gives it
// its jumps back.
func (p *PlayerGameObject) settle(m *playerMotion) {
	p.wrap(m)
	if m.onGround {
		m.jumpCount = 0
	}
}

// storeMotion makes m, with any change of velocity since moveTo, the player's
// location at now.
func (p *PlayerGameObject) storeMotion(m *playerMotion, now time.Time) {
	p.setStates(map[string]interface{}{
		constants.StateX:                 m.x,
		constants.StateY:                 m.y,
		constants.StateDx:                m.dx,
		constants.StateDy:                m.dy,
		constants.StateJumpCount:         m.jumpCount,
		constants.StateLastLocUpdateTime: now,
	})
	p.onGround = m.onGround && m.dy == 0
}
