package game_objects

import (
	"math"
	"slices"
	"time"

	"go-ws-server/pkg/server/constants"
)

// stompMinFallPxPerSec is the slowest fall that stomps.
const stompMinFallPxPerSec = constants.PlayerStompMinFallMetersPerSec * constants.PxPerMeter

// stompSpeedSlopPxPerSec is the part of stompSpeedSlack that covers the clock. On a wall
// clock each player handles a tick at a slightly different time, so two that fall together
// differ a little in the way they cover and in the speed they have.
const stompSpeedSlopPxPerSec = 1.0

// stompCheckpoint is where and when a stomp check saw a player.
type stompCheckpoint struct {
	x, y float64
	at   time.Time
}

// stompPath is a player's way from one stomp check to the next, as a straight line.
type stompPath struct {
	player   *PlayerGameObject
	radius   float64
	from, to stompCheckpoint
}

// ResolveStomps finds the players that landed on another one's head since the last call,
// kills the ones below, unless a shield saves them, and bounces the ones above. It returns
// the players it changed and the events that raises. The room calls it after all its players
// have handled a tick, so the result does not depend on which of them moved first.
// roomObjects holds the room's objects in the order they entered it: of two players that
// stomp the same one, the first gets the kill.
func ResolveStomps(roomID string, roomObjects []GameObject) ([]*PlayerGameObject, []*GameEvent) {
	var players []*PlayerGameObject
	var paths []*stompPath
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok {
			continue
		}
		players = append(players, player)
		if path := player.stompPath(); path != nil {
			paths = append(paths, path)
		}
	}

	// Find every stomp before applying any: a player that is stomped can stomp another
	// one at the same time
	var stompers, changed []*PlayerGameObject
	killers := make(map[*PlayerGameObject]*PlayerGameObject)
	for _, above := range paths {
		for _, below := range paths {
			// A teammate does not stomp
			if above == below || !CanHarm(above.player, below.player) || !above.stomps(below) {
				continue
			}
			if !slices.Contains(stompers, above.player) {
				stompers = append(stompers, above.player)
			}
			if killers[below.player] == nil {
				killers[below.player] = above.player
			}
		}
	}

	var events []*GameEvent
	died := make(map[*PlayerGameObject]bool)
	for _, player := range players {
		if killer := killers[player]; killer != nil {
			playerDied, deathEvents := player.dieAndDropArrow(roomID, killer.GetID(), "")
			events = append(events, deathEvents...)
			if playerDied {
				died[player] = true
				killer.countStompKill()
			}
			changed = append(changed, player)
		}
	}
	for _, player := range stompers {
		// A player that died does not bounce, also when it has respawned already
		if !died[player] {
			player.bounce()
			changed = append(changed, player)
		}
	}

	for _, player := range players {
		player.recordStompCheck()
	}
	return changed, events
}

// stomps reports whether the player of s lands on the head of the one of other: at the
// first moment they touch, it is far enough above, and it is coming down on the other one
// fast enough.
func (s *stompPath) stomps(other *stompPath) bool {
	// A player that another one rises into has not landed on it, and neither has one that
	// falls together with it
	speed := s.fallSpeed()
	if speed < stompMinFallPxPerSec || speed <= other.fallSpeed()+s.speedSlack() {
		return false
	}

	// The position of s relative to other, and how it changes over the whole path
	startX, startY := s.from.x-other.from.x, s.from.y-other.from.y
	endX, endY := s.to.x-other.to.x, s.to.y-other.to.y
	moveX, moveY := endX-startX, endY-startY
	if moveY <= 0 {
		return false
	}
	// How far apart the centers of the two are when they touch
	contactPx := s.radius + other.radius
	at, touches := firstContact(startX, startY, moveX, moveY, contactPx)
	// Within the same angle of straight up, whatever the size of the two
	minHeight := constants.PlayerStompMinHeightPx * contactPx / (2 * constants.PlayerRadius)
	return touches && startY+at*moveY <= -minHeight
}

// fallSpeed returns how fast the player moved down over the path, in px/s: below 0 if it
// rose, and 0 if no time passed.
func (s *stompPath) fallSpeed() float64 {
	elapsed := s.to.at.Sub(s.from.at).Seconds()
	if elapsed <= 0 {
		return 0
	}
	return (s.to.y - s.from.y) / elapsed
}

// speedSlack returns how much faster than another player, in px/s, the player of s must
// come down to count as coming down on it. A player moves by the speed it had at the start
// of a step, so inputs that split its tick into shorter steps, or a wall jump's lock that
// ends in it, make it cover more than one that falls together with it: up to half of what
// gravity adds to the speed over the path, under the room's gravity at the time.
// The slack stays below the slowest fall that stomps, so that such a fall onto a standing
// player always does, however long the tick.
func (s *stompPath) speedSlack() float64 {
	const gravity = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	slack := stompSpeedSlopPxPerSec + gravity*s.player.roomEffects.gravitySeconds(s.from.at, s.to.at)/2
	return math.Min(slack, stompMinFallPxPerSec-stompSpeedSlopPxPerSec)
}

// firstContact returns the part of a relative move, from 0 to 1, after which two players, whose
// centers are contactPx apart when they touch, first do so, and whether they do. Players that
// overlap at its start have touched before.
func firstContact(startX, startY, moveX, moveY, contactPx float64) (float64, bool) {
	overlap := func(x, y float64) bool { return math.Hypot(x, y) < contactPx }
	if overlap(startX, startY) {
		return 0, false
	}
	// The first time t at which |start + t*move| is the contact distance
	a := moveX*moveX + moveY*moveY
	b := startX*moveX + startY*moveY
	c := startX*startX + startY*startY - contactPx*contactPx
	discriminant := b*b - a*c
	if b >= 0 || discriminant < 0 {
		return 0, false
	}
	at := (-b - math.Sqrt(discriminant)) / a
	// Players that overlap at the end do so at the start of the next move, which finds no
	// contact then. So this one must, whatever the rounding of at.
	if at > 1 && !overlap(startX+moveX, startY+moveY) {
		return 0, false
	}
	return math.Max(0, math.Min(at, 1)), true
}

// stompPath returns the player's way since the last stomp check, or nil if it is dead or
// has died, respawned or crossed the room's edge since then.
func (p *PlayerGameObject) stompPath() *stompPath {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	here := p.stompPosition()
	if p.stompCheck == nil || here == nil {
		return nil
	}
	return &stompPath{player: p, radius: p.radius(), from: *p.stompCheck, to: *here}
}

// recordStompCheck makes the player's stored location the start of its next stomp path.
func (p *PlayerGameObject) recordStompCheck() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	p.stompCheck = p.stompPosition()
}

// stompPosition returns the player's stored location, or nil if it is dead. The caller
// must hold eventMutex.
func (p *PlayerGameObject) stompPosition() *stompCheckpoint {
	x, y, alive := p.Location()
	if !alive {
		return nil
	}
	at, _ := p.GetStateValue(constants.StateLastLocUpdateTime)
	return &stompCheckpoint{x: x, y: y, at: at.(time.Time)}
}

// dieAndDropArrow kills the player by a stomp, a blast or the lava, unless its shield saves it.
// It reports whether the player died, and returns the events that raises, where the one of the
// death names cause unless that is empty. One that dies drops one of its arrows if it has any. An
// arrow that kills is used up and the dropped one replaces it; the others use up none, so the
// dropped one comes out of the player's own count.
func (p *PlayerGameObject) dieAndDropArrow(roomID, killerID, cause string) (bool, []*GameEvent) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	// Before the death, which can move the player to a spawn location at once
	x, y, _ := p.Location()
	if absorbed, popEvents := p.absorbDeath(roomID, x, y, p.clock.Now()); absorbed {
		return false, popEvents
	}
	var events []*GameEvent
	if arrowCount, exists := p.GetStateValue(constants.StateArrowCount); exists && arrowCount.(int) > 0 {
		events = append(events, p.dropArrow(roomID))
		p.SetState(constants.StateArrowCount, arrowCount.(int)-1)
	}
	p.handleDeath()
	return true, append(events, p.diedEvent(roomID, killerID, cause, x, y))
}

// bounce sends the player up after a stomp.
func (p *PlayerGameObject) bounce() {
	p.throwUp(constants.PlayerStompBounceMetersPerSec*constants.PxPerMeter, false)
}

// throwUp sends the player up at speed, in px/s, off another player or the ground. That counts
// as a landing: it gets its air moves back, and a commitment or a dash ends. byGiant says that a
// giant's landing threw it.
func (p *PlayerGameObject) throwUp(speed float64, byGiant bool) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	value, _ := p.GetStateValue(constants.StateLastLocUpdateTime)
	lastUpdate := value.(time.Time)
	// A move of no time: it only reads the stored motion, so it needs no solids
	motion := p.moveTo(lastUpdate, nil)
	motion.land()
	if motion.dashing {
		motion.endDash()
	}
	motion.dy = -speed
	motion.thrown = byGiant
	p.storeMotion(motion, lastUpdate)
}
