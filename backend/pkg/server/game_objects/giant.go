package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// giantDuration is how long a player stays a giant.
	giantDuration = time.Duration(constants.GiantDurationSec * float64(time.Second))
	// giantShakeMinFallPxPerSec is the slowest fall that makes a giant's landing shake.
	giantShakeMinFallPxPerSec = constants.GiantShakeMinFallMetersPerSec * constants.PxPerMeter
)

// ResolveShakes throws up the living players that stand on the ground near where a giant has
// landed hard since the last call. It returns the players it changed. The room calls it after
// all its players have handled a tick and those who die by a stomp, a blast or the lava in it
// are dead. Every landing is found before anybody is thrown, so that two giants that land together throw
// each other.
func ResolveShakes(roomObjects []GameObject) []*PlayerGameObject {
	type giantLanding struct {
		giant *PlayerGameObject
		at    *geo.Point
	}
	var players []*PlayerGameObject
	var landings []giantLanding
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok {
			continue
		}
		players = append(players, player)
		if at := player.takeShake(); at != nil {
			landings = append(landings, giantLanding{giant: player, at: at})
		}
	}
	if len(landings) == 0 {
		return nil
	}

	var thrown []*PlayerGameObject
	for _, player := range players {
		x, y, standing := player.standsAt()
		if !standing {
			continue
		}
		for _, landing := range landings {
			if landing.giant != player && math.Hypot(x-landing.at.X, y-landing.at.Y) <= constants.GiantShakeReachPx {
				player.throwUp(constants.GiantThrowSpeedMetersPerSec*constants.PxPerMeter, true)
				thrown = append(thrown, player)
				break
			}
		}
	}
	return thrown
}

// takeShake returns where the player, as a giant, landed hard since the last call, or nil if it
// did not.
func (p *PlayerGameObject) takeShake() *geo.Point {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	at := p.shakeAt
	p.shakeAt = nil
	return at
}

// standsAt returns the player's stored location, and whether it is alive and at rest on the
// ground there.
func (p *PlayerGameObject) standsAt() (x, y float64, standing bool) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	x, y, alive := p.Location()
	return x, y, alive && p.onGround
}

// fits reports whether a player of a radius can be stored at (x, y): it overlaps none of solids
// there, and is not past the room's wrap line.
func (p *PlayerGameObject) fits(x, y, radius float64, solids []*geo.Polygon) bool {
	wrappedX, wrappedY := p.wrapPosition(x, y)
	return wrappedX == x && wrappedY == y && !overlapsAny(x, y, radius, solids)
}

// grow makes the player as big as a giant in m, from its feet up, if it fits there. The caller
// must hold eventMutex, and stores m.
func (p *PlayerGameObject) grow(m *playerMotion) {
	const radius = constants.GiantRadiusPx
	y := m.y + m.radius - radius
	if m.radius < radius && p.fits(m.x, y, radius, m.solids) {
		m.y = y
		m.radius = radius
	}
}

// isGiant reports whether the player is bigger than normal. One that has taken the item is not
// until it fits.
func (m *playerMotion) isGiant() bool {
	return m.radius > constants.PlayerRadius
}

// encloses reports whether shape is an arrow in flight that lies wholly inside the player's
// circle, and where. Such a line crosses no boundary, so it does not collide with the circle. A
// giant is wide enough that one can fly that far into it in a tick, or be there when it grows.
func (m *playerMotion) encloses(shape geo.Shape) (bool, []*geo.Point) {
	line, ok := shape.(*geo.Line)
	if !ok || math.Hypot(line.A.X-m.x, line.A.Y-m.y) >= m.radius || math.Hypot(line.B.X-m.x, line.B.Y-m.y) >= m.radius {
		return false, nil
	}
	return true, []*geo.Point{line.A}
}

// expireGiant gives a giant whose time has ended by now its normal size back. It shrinks towards
// its feet, so that it fits wherever it was.
func (m *playerMotion) expireGiant(now time.Time) {
	if m.isGiant() && !now.Before(m.giantEnd) {
		m.y += m.radius - constants.PlayerRadius
		m.radius = constants.PlayerRadius
	}
}

// touchGround notes that the player has touched the ground under it. A giant that came down on it
// fast enough shakes it, unless another giant's landing had thrown it up: two giants would
// otherwise throw each other until their time ends.
func (m *playerMotion) touchGround() {
	m.onGround = true
	if m.isGiant() && !m.thrown && m.fallSpeed >= giantShakeMinFallPxPerSec {
		m.shakes = true
	}
}

// shrinkNow gives the player its normal size at once, towards its feet, as when it dies.
// The caller must hold eventMutex.
func (p *PlayerGameObject) shrinkNow() {
	_, y, _ := p.Location()
	p.setStates(map[string]interface{}{
		constants.StateY:      y + p.radius() - constants.PlayerRadius,
		constants.StateRadius: constants.PlayerRadius,
	})
}
