package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// blackHoleLifetime is how long a black hole stays open.
	blackHoleLifetime = time.Duration(constants.BlackHoleLifetimeSec * float64(time.Second))
	// arrowSlideStepPx bounds each step of an arrow that slides towards a black hole. It is
	// well below the size of a block, so that no step carries an arrow through one.
	arrowSlideStepPx = constants.ArrowGroundedRadiusPx / 2
)

// ResolveBlackHoles opens the black holes of the black hole arrows that landed since the last
// call, pulls the living players and the loose arrows in their reach towards them, and closes
// those whose time is up. It returns the objects it changed. The room calls it after all its
// objects have handled a tick and before it resolves stomps, blasts and swaps, so those see
// where the pull put the players.
func ResolveBlackHoles(roomObjects []GameObject) []GameObject {
	var changed []GameObject
	var holes []*ArrowGameObject
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || !arrow.isBlackHole() {
			continue
		}
		open, arrowChanged := arrow.updateBlackHole()
		if arrowChanged {
			changed = append(changed, arrow)
		}
		if open {
			holes = append(holes, arrow)
		}
	}
	if len(holes) == 0 {
		// Nobody is in reach of a hole, so every pull ends
		for _, obj := range roomObjects {
			if player, ok := obj.(*PlayerGameObject); ok {
				player.endPull()
			}
		}
		return changed
	}

	solids := solidPolygons(roomObjects)
	centers := make([]*geo.Point, len(holes))
	for i, hole := range holes {
		centers[i] = hole.position()
		for _, arrow := range hole.gatherArrows(centers[i], roomObjects, solids) {
			changed = append(changed, arrow)
		}
	}
	now := holes[0].clock.Now()
	for _, obj := range roomObjects {
		if player, ok := obj.(*PlayerGameObject); ok && player.pullTowards(centers, solids, now) {
			changed = append(changed, player)
		}
	}
	return changed
}

// isBlackHole reports whether the arrow is a black hole arrow, or the open black hole that one
// became where it landed.
func (a *ArrowGameObject) isBlackHole() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindBlackHole
}

// updateBlackHole moves a black hole arrow on at the end of a tick: once it has landed for good
// it opens, and after blackHoleLifetime it closes and is an ordinary arrow. It reports whether
// the hole is open now, and whether the arrow's state changed. Call it only if isBlackHole.
func (a *ArrowGameObject) updateBlackHole() (open, changed bool) {
	if !a.landedForGood() {
		return false, false
	}
	now := a.clock.Now()
	if a.holeSince.IsZero() {
		a.holeSince = now
		a.holePulledAt = now
		a.SetState(constants.StateReach, constants.BlackHoleReachPx)
		changed = true
	}
	if now.Sub(a.holeSince) >= blackHoleLifetime {
		a.setStates(map[string]interface{}{
			constants.StateKind:  "",
			constants.StateReach: 0.0,
		})
		return false, true
	}
	return true, changed
}

// gatherArrows slides the loose arrows in the reach of the open black hole a, at center, towards
// it, for the time since it last did. Arrows stop at blocks, and at the centre. A loose arrow is
// one that has landed for good with no kind: not a mine, a bomb arrow or another black hole. It
// returns the arrows it moved.
func (a *ArrowGameObject) gatherArrows(center *geo.Point, roomObjects []GameObject, solids []*geo.Polygon) []*ArrowGameObject {
	now := a.clock.Now()
	move := now.Sub(a.holePulledAt).Seconds() * constants.BlackHoleArrowSpeedPxPerSec
	a.holePulledAt = now
	if move <= 0 {
		return nil
	}
	var moved []*ArrowGameObject
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || arrow == a || !arrow.landedForGood() {
			continue
		}
		if kind, _ := arrow.GetStateValue(constants.StateKind); kind != "" {
			continue
		}
		from := arrow.position()
		if math.Hypot(center.X-from.X, center.Y-from.Y) > constants.BlackHoleReachPx {
			continue
		}
		if arrow.slideTowards(center, move, solids) {
			moved = append(moved, arrow)
		}
	}
	return moved
}

// slideTowards moves a landed arrow up to distance towards center, in short steps, and stops
// before its point would enter one of solids. It reports whether the arrow moved.
func (a *ArrowGameObject) slideTowards(center *geo.Point, distance float64, solids []*geo.Polygon) bool {
	from := a.position()
	offX, offY := center.X-from.X, center.Y-from.Y
	length := math.Hypot(offX, offY)
	if length == 0 {
		return false
	}
	distance = math.Min(distance, length)
	steps := max(1, int(math.Ceil(distance/arrowSlideStepPx)))
	x, y := from.X, from.Y
	for step := 1; step <= steps; step++ {
		part := distance / length * float64(step) / float64(steps)
		nextX, nextY := from.X+part*offX, from.Y+part*offY
		if insideAny(geo.NewPoint(nextX, nextY), solids) {
			break
		}
		x, y = nextX, nextY
	}
	if x == from.X && y == from.Y {
		return false
	}
	a.setStates(map[string]interface{}{
		constants.StateX: x,
		constants.StateY: y,
	})
	return true
}

// blackHolePull returns the acceleration with which the black holes at centers pull a player
// whose centre is at (x, y), and whether any of them reaches it. Each pulls towards its centre,
// with BlackHolePullPxPerSec2 there and less further out, down to 0 at the edge of its reach.
func blackHolePull(x, y float64, centers []*geo.Point) (ax, ay float64, inReach bool) {
	for _, center := range centers {
		offX, offY := center.X-x, center.Y-y
		distance := math.Hypot(offX, offY)
		if distance > constants.BlackHoleReachPx {
			continue
		}
		inReach = true
		if distance == 0 {
			// At the centre there is no way to pull in
			continue
		}
		strength := constants.BlackHolePullPxPerSec2 * (1 - distance/constants.BlackHoleReachPx)
		ax += offX / distance * strength
		ay += offY / distance * strength
	}
	return ax, ay, inReach
}

// pullTowards moves the player by its pull velocity, which the black holes at centers change,
// for the time since the last pull, and stops it at solids. The pull velocity is the player's
// own, apart from dx and dy, so that its keys do not change it. A player that is dead, dashing
// or out of reach of every hole is not pulled, and loses its pull velocity. It reports whether
// the player moved.
func (p *PlayerGameObject) pullTowards(centers []*geo.Point, solids []*geo.Polygon, now time.Time) bool {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	x, y, alive := p.Location()
	ax, ay, inReach := blackHolePull(x, y, centers)
	if !alive || !inReach || p.dashing {
		p.dropPull()
		return false
	}
	elapsed := 0.0
	if !p.pulledAt.IsZero() {
		elapsed = now.Sub(p.pulledAt).Seconds()
	}
	p.pulledAt = now
	if elapsed <= 0 {
		return false
	}

	p.pullDx += (ax - constants.BlackHolePullDragPerSec*p.pullDx) * elapsed
	p.pullDy += (ay - constants.BlackHolePullDragPerSec*p.pullDy) * elapsed
	if speed := math.Hypot(p.pullDx, p.pullDy); speed > constants.BlackHoleMaxPullPxPerSec {
		p.pullDx *= constants.BlackHoleMaxPullPxPerSec / speed
		p.pullDy *= constants.BlackHoleMaxPullPxPerSec / speed
	}
	jumpCount, _ := p.GetStateValue(constants.StateJumpCount)
	m := &playerMotion{
		x: x, y: y, startX: x, startY: y, dx: p.pullDx, dy: p.pullDy,
		jumpCount: jumpCount.(int), kicking: p.kicking, lastWrap: p.lastWrap, walkDx: p.walkVelocity(),
		solids: solids,
	}
	m.boots, m.bootsEnd = p.featherBoots(now)
	m.travel(p.pullDx*elapsed, p.pullDy*elapsed)
	pullDx := m.dx
	p.wrap(m)
	// A wrap across the top or bottom edge counts as the player's own
	p.lastWrap = m.lastWrap
	states := map[string]interface{}{
		constants.StateX: m.x,
		constants.StateY: m.y,
	}
	if m.jumpCount != jumpCount.(int) {
		// The wrap crossed the whole room and ended a commitment (wrapVertically). The keys
		// then set the player's own dx, not the pull velocity that the motion holds here
		states[constants.StateJumpCount] = m.jumpCount
		if !p.kicking {
			states[constants.StateDx] = m.walkDx
		}
		m.dx = pullDx
	}
	// A block stopped the pull on the axes where it is now 0
	p.pullDx, p.pullDy = m.dx, m.dy
	if m.x == x && m.y == y {
		return false
	}
	p.setStates(states)
	if m.y != y {
		// The next tick finds out whether there is ground here
		p.onGround = false
	}
	return true
}

// endPull drops the player's pull velocity, as when no black hole reaches it.
func (p *PlayerGameObject) endPull() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	p.dropPull()
}

// dropPull drops the player's pull velocity. The caller must hold eventMutex.
func (p *PlayerGameObject) dropPull() {
	p.pullDx, p.pullDy = 0, 0
	p.pulledAt = time.Time{}
}
