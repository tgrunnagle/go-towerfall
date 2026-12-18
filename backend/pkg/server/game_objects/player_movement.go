package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// maxMoveStepPx bounds each step of a player's movement. It is below the radius of any
	// player, so a step from a free position cannot put the player's center inside a solid.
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

// wrapWay is the way a player crossed the top or bottom edge of the room.
type wrapWay int

const (
	wrapUp    wrapWay = -1
	noWrapYet wrapWay = 0
	wrapDown  wrapWay = 1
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

// cornerContacts holds a point of contact with a corner that is not close to either axis, or
// nil, for each side the player can be on: left or right of the point, and above or below it.
type cornerContacts struct {
	leftAbove, leftBelow, rightAbove, rightBelow *geo.Point
}

// add records c if it is such a contact.
func (cc *cornerContacts) add(c *contact, x, y float64) {
	if c.axisX != 0 || c.axisY != 0 {
		return
	}
	switch left, above := x < c.point.X, y < c.point.Y; {
	case left && above:
		cc.leftAbove = c.point
	case left:
		cc.leftBelow = c.point
	case above:
		cc.rightAbove = c.point
	default:
		cc.rightBelow = c.point
	}
}

// playerMotion is a player's position and velocity while it is being moved.
type playerMotion struct {
	x, y, dx, dy float64
	// radius is the radius of the player's circle, which is bigger for a giant until giantEnd
	radius   float64
	giantEnd time.Time
	// fallSpeed is how fast the player moves down in this part of its move, without what gravity
	// adds meanwhile, so that a resting player has none however long the tick
	fallSpeed float64
	// shakes says that the player, as a giant, has landed hard
	shakes bool
	// thrown says that a giant's landing threw the player up, and that it has neither landed
	// nor jumped, dashed or fallen fast since
	thrown bool
	// startX and startY are the position the motion began at
	startX, startY float64
	onGround       bool
	// jumpCount is the air moves used, jumps and dashes. Touching ground or a stomp resets
	// it to 0 and a wall jump sets it to 1
	jumpCount int
	// boots says that the player wears feather boots until bootsEnd
	boots    bool
	bootsEnd time.Time
	// dashing says that the player dashes until dashEnd
	dashing bool
	dashEnd time.Time
	// kicking says that the player flies off a wall until kickEnd and cannot steer
	kicking bool
	kickEnd time.Time
	// lastWall is the side of the wall the player last kicked off since it landed
	lastWall wallSide
	// lastWrap is the way the player last wrapped across the top or bottom edge since it
	// landed
	lastWrap wrapWay
	// walkDx is the horizontal velocity the held keys ask for
	walkDx float64
	// effects are those of the player's room, which set its gravity, and may be nil
	effects *RoomEffects
	solids  []*geo.Polygon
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

// findContact returns the contact of a player of a radius with solid when centered at
// (x, y), or nil if they do not touch.
func findContact(x, y, radius float64, solid *geo.Polygon) *contact {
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
		c.pushX = c.axisX * axisPush(radius, dist, normX, offY)
	case math.Abs(normY) > axisLimit:
		c.axisY = math.Copysign(1, normY)
		c.pushY = c.axisY * axisPush(radius, dist, normY, offX)
	default:
		c.pushX = normX * math.Max(0, c.depth)
		c.pushY = normY * math.Max(0, c.depth)
	}
	return c
}

// axisPush returns how far the player must move along an axis to be one radius from
// a contact point that is signedDist away, where norm is the contact normal's
// component on that axis and cross is the offset on the other axis.
func axisPush(radius, signedDist, norm, cross float64) float64 {
	clearance := math.Sqrt(math.Max(0, radius*radius-cross*cross))
	return math.Max(0, clearance-signedDist*math.Abs(norm))
}

// pushOut moves the player out of the solids it overlaps, deepest first, and
// cancels its velocity into each surface it touches. It reports whether the player
// ended up clear of every solid.
func (m *playerMotion) pushOut(solids []*geo.Polygon) bool {
	var corners cornerContacts
	for range maxPushOuts {
		var deepest *contact
		for _, solid := range solids {
			c := findContact(m.x, m.y, m.radius, solid)
			if c == nil {
				continue
			}
			m.touch(c)
			corners.add(c, m.x, m.y)
			if c.depth > contactSlopPx && (deepest == nil || c.depth > deepest.depth) {
				deepest = c
			}
		}
		if deepest == nil {
			m.touchBetween(corners)
			return true
		}
		m.x += deepest.pushX
		m.y += deepest.pushY
	}
	m.touchBetween(corners)
	return !overlapsAny(m.x, m.y, m.radius, solids)
}

// touchBetween applies the contacts of one push-out with corners. The player slides past one
// corner, but two that hold a giant from both sides are a gap that it is too big for. Together
// they stop it as a surface does, so that it stands on a gap of three blocks and can jump. The gaps
// that are too narrow for a player of the normal size never hold it by such corners alone.
func (m *playerMotion) touchBetween(corners cornerContacts) {
	if !m.isGiant() {
		return
	}
	if corners.leftAbove != nil && corners.rightAbove != nil {
		m.touch(&contact{point: corners.leftAbove, axisY: -1})
	}
	if corners.leftBelow != nil && corners.rightBelow != nil {
		m.touch(&contact{point: corners.leftBelow, axisY: 1})
	}
	if corners.leftAbove != nil && corners.leftBelow != nil {
		m.touch(&contact{point: corners.leftAbove, axisX: -1})
	}
	if corners.rightAbove != nil && corners.rightBelow != nil {
		m.touch(&contact{point: corners.rightAbove, axisX: 1})
	}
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
		m.touchGround()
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

// overlapsAny reports whether a player of a radius centered at (x, y) overlaps any of solids.
func overlapsAny(x, y, radius float64, solids []*geo.Polygon) bool {
	for _, solid := range solids {
		if c := findContact(x, y, radius, solid); c != nil && c.depth > contactSlopPx {
			return true
		}
	}
	return false
}

// committed reports whether the player has used its last air move, so that it cannot
// steer until it lands, on the ground or on another player, or kicks off a wall.
func (m *playerMotion) committed() bool {
	return m.jumpCount >= m.airMoves()
}

// stopped reports whether the player has no velocity on either axis.
func (m *playerMotion) stopped() bool {
	return m.dx == 0 && m.dy == 0
}

// steerable reports whether the player's keys set its velocity now. Those of a dashing
// or committed player, or of one kicking off a wall, count only once that ends.
func (m *playerMotion) steerable() bool {
	return !m.dashing && !m.kicking && !m.committed()
}

// resting reports whether the ground holds the player up.
func (m *playerMotion) resting() bool {
	return m.onGround && m.dy == 0
}

// moveTo moves the player to now, stopping at the solid objects among roomObjects. A
// dash, a wall jump's lock, feather boots or a giant's time that end on the way split the move at
// their end time, and so does a change of the room's gravity. It reads the player's state but does
// not change it.
func (p *PlayerGameObject) moveTo(now time.Time, roomObjects []GameObject) *playerMotion {
	number := func(key string) float64 {
		value, _ := p.GetStateValue(key)
		return value.(float64)
	}
	jumpCount, _ := p.GetStateValue(constants.StateJumpCount)
	lastUpdate, _ := p.GetStateValue(constants.StateLastLocUpdateTime)
	m := &playerMotion{
		x: number(constants.StateX), y: number(constants.StateY),
		dx: number(constants.StateDx), dy: number(constants.StateDy),
		radius:    number(constants.StateRadius),
		jumpCount: jumpCount.(int),
		dashing:   p.dashing,
		dashEnd:   p.dashEnd,
		kicking:   p.kicking,
		kickEnd:   p.kickEnd,
		lastWall:  p.lastWall,
		lastWrap:  p.lastWrap,
		thrown:    p.thrown,
		walkDx:    p.walkVelocity(),
		effects:   p.roomEffects,
		solids:    solidPolygons(roomObjects),
	}
	m.startX, m.startY = m.x, m.y

	from := lastUpdate.(time.Time)
	m.boots, m.bootsEnd = p.featherBoots(from)
	_, m.giantEnd = p.timedEffect(constants.ItemKindGiant, from)
	m.expireGiant(from)
	if m.dashing {
		from = m.dashTo(from, now)
		if m.dashing || !from.Before(now) {
			return m
		}
	}
	for {
		end, ends := m.nextEnd(now)
		m.fall(from, end)
		if !ends {
			return m
		}
		from = end
		m.expireBoots(end)
		m.expireGiant(end)
		if m.kicking && !end.Before(m.kickEnd) {
			m.endKick()
		}
	}
}

// nextEnd returns when the first of a wall jump's lock, feather boots and a giant's time ends, if
// one does so by now, and whether one does. Otherwise the time is now.
func (m *playerMotion) nextEnd(now time.Time) (end time.Time, ends bool) {
	end = now
	if m.kicking && !end.Before(m.kickEnd) {
		end, ends = m.kickEnd, true
	}
	if m.boots && !end.Before(m.bootsEnd) {
		end, ends = m.bootsEnd, true
	}
	if m.isGiant() && !end.Before(m.giantEnd) {
		end, ends = m.giantEnd, true
	}
	return end, ends
}

// dashTo moves a dashing player from one time towards now, until the dash ends. It
// returns the time reached, which is now if the dash goes on. A dash that surfaces have
// stopped on every axis it moves along ends at once.
func (m *playerMotion) dashTo(from, now time.Time) time.Time {
	to := now
	if m.dashEnd.Before(now) {
		to = m.dashEnd
	}
	duration := to.Sub(from)
	m.fallSpeed = m.dy
	used := m.travel(m.dx*duration.Seconds(), m.dy*duration.Seconds())
	if m.onGround {
		m.jumpCount = 0
	}
	if m.stopped() {
		to = from.Add(time.Duration(used * float64(duration)))
	}
	// Before the end of the dash, which depends on the air moves the player then has
	m.expireBoots(to)
	m.expireGiant(to)
	if m.stopped() || !now.Before(m.dashEnd) {
		m.endDash()
	}
	return to
}

// fall moves a player that is not dashing from one time to another. Where the room's gravity
// changes on the way, the move is split there.
func (m *playerMotion) fall(from, to time.Time) {
	for _, phase := range m.effects.gravityPhases(from, to) {
		m.fallFor(phase.seconds, phase.ratio)
	}
}

// fallFor moves a player that is not dashing for elapsedSec: by the velocity it had, which
// gravity, ratio times the normal one, then changes.
func (m *playerMotion) fallFor(elapsedSec, ratio float64) {
	const gravity = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	const maxSpeed = constants.MaxVelocityMetersPerSec * constants.PxPerMeter
	moveX, moveY := m.dx*elapsedSec, m.dy*elapsedSec
	m.fallSpeed = m.dy
	m.dx = capVelocity(m.dx, maxSpeed)
	m.dy = capVelocity(m.pulledDown(gravity*ratio*elapsedSec), maxSpeed)
	m.travel(moveX, moveY)
}

// travel moves the player by (moveX, moveY) in short steps, stopping at the solids. It
// returns the part of the move, from 0 to 1, after which the player was stopped on both
// axes, or 1 if it was not.
func (m *playerMotion) travel(moveX, moveY float64) float64 {
	steps := 1
	if len(m.solids) > 0 {
		steps = max(1, int(math.Ceil(math.Hypot(moveX, moveY)/maxMoveStepPx)))
	}
	stepX, stepY := moveX/float64(steps), moveY/float64(steps)
	for step := range steps {
		prevX, prevY := m.x, m.y
		m.x += stepX
		m.y += stepY
		if !m.pushOut(m.solids) && !overlapsAny(prevX, prevY, m.radius, m.solids) {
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
			return float64(step+1) / float64(steps)
		}
	}
	return 1
}

// wrap applies the room wrap to the player. A wrap that would land inside a solid
// is blocked: the player goes back to its starting coordinate on the wrapped axis and
// stops on it, as if the wrap line were a wall there. Every stored position must have
// been wrapped, or that starting coordinate could itself be past the wrap line and
// the player would hang there. A wrap that is not blocked also drops the player's last
// stomp check, and one across the top or bottom edge can end a commitment (see
// wrapVertically). One across the bottom edge is noted for ResolveLava.
func (p *PlayerGameObject) wrap(m *playerMotion) {
	wrappedX, wrappedY := p.wrapPosition(m.x, m.y)
	if wrappedX == m.x && wrappedY == m.y {
		return
	}

	landed := *m
	landed.x, landed.y = wrappedX, wrappedY
	if landed.pushOut(m.solids) && math.Hypot(landed.x-wrappedX, landed.y-wrappedY) <= maxWrapPushPx {
		if wrappedY != m.y {
			down := wrappedY < m.y
			landed.wrapVertically(down)
			if down {
				p.fellOutAt = p.clock.Now()
			}
		}
		*m = landed
		// The next stomp check takes the player's way as a straight line, which this was
		// not, so it must skip the player
		p.stompCheck = nil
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

// wrapVertically records a wrap across the top or bottom edge, down when down is true. A
// committed player that wraps the same way as last time without landing in between has
// crossed the whole room: a player that falls through a gap with nothing under it would
// loop until it died, unable to steer out of the gap. So that ends the commitment as a wall
// jump does: it leaves the player one air move, or two with feather boots, and dx follows the
// held keys. During a dash the end rule does that instead. The first wrap of a fall, out of
// the room, does not.
func (m *playerMotion) wrapVertically(down bool) {
	way := wrapUp
	if down {
		way = wrapDown
	}
	looped := way == m.lastWrap
	m.lastWrap = way
	if !looped || !m.committed() {
		return
	}
	m.jumpCount = constants.PlayerMaxJumps - 1
	if !m.dashing && !m.kicking {
		m.dx = m.walkDx
	}
}

// settle finishes a move: it wraps the player and, if it touched the ground, gives it
// its air moves back, which ends a commitment and a wall jump's lock and forgets the last
// wall. A dash that a blocked wrap stopped ends here.
func (p *PlayerGameObject) settle(m *playerMotion) {
	p.wrap(m)
	if m.onGround {
		m.land()
	}
	if m.dashing && m.stopped() {
		m.endDash()
	}
}

// land gives the player its air moves back, which ends a commitment or a wall jump's lock:
// dx then follows the held keys. During a dash the end rule does that instead. It also
// forgets the last wall.
func (m *playerMotion) land() {
	if (m.committed() || m.kicking) && !m.dashing {
		m.dx = m.walkDx
	}
	m.kicking = false
	m.lastWall = noWall
	m.lastWrap = noWrapYet
	m.thrown = false
	m.jumpCount = 0
}

// storeMotion makes m, with any change of velocity since moveTo, the player's
// location at now.
func (p *PlayerGameObject) storeMotion(m *playerMotion, now time.Time) {
	if p.stompCheck != nil {
		// To grow or to shrink is not to rise or to fall
		p.stompCheck.y += p.radius() - m.radius
	}
	if m.shakes {
		p.shakeAt = geo.NewPoint(m.x, m.y)
	}
	p.setStates(map[string]interface{}{
		constants.StateRadius:            m.radius,
		constants.StateX:                 m.x,
		constants.StateY:                 m.y,
		constants.StateDx:                m.dx,
		constants.StateDy:                m.dy,
		constants.StateJumpCount:         m.jumpCount,
		constants.StateLastLocUpdateTime: now,
	})
	p.dashing, p.dashEnd = m.dashing, m.dashEnd
	p.kicking, p.kickEnd, p.lastWall = m.kicking, m.kickEnd, m.lastWall
	p.lastWrap = m.lastWrap
	p.thrown = m.thrown
	p.onGround = m.resting()
}
