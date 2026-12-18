package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// magnetDuration is how long a magnet lasts.
	magnetDuration = time.Duration(constants.MagnetDurationSec * float64(time.Second))
	// magnetStepPx bounds each step of an arrow that a magnet pulls, so that it passes no player
	// and no clear place on its way unseen.
	magnetStepPx = constants.ArrowGroundedRadiusPx / 2
)

// magnetPull is what a magnet does in one tick.
type magnetPull struct {
	center   *geo.Point // of its holder
	distance float64    // how far it pulls an arrow
}

// ResolveMagnets pulls the loose arrows of the room towards the players with a magnet, and drops
// them once no magnet acts any more. It returns the arrows it changed. The room calls it last
// after a tick, when everyone who dies in it is dead and every other check has moved whom it
// moves.
//
// An arrow goes to the nearest holder that has room for it, through blocks. It stops at the first
// player with room that it touches, who picks it up in its own next tick.
func ResolveMagnets(roomObjects []GameObject) []GameObject {
	var pulls []magnetPull
	// The circles of the players that can pick up an arrow
	var takers []*geo.Circle
	acting := false
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok {
			continue
		}
		seconds, active := player.spendMagnet()
		acting = acting || active
		x, y, alive := player.Location()
		arrowCount, _ := player.GetStateValue(constants.StateArrowCount)
		if !alive || arrowCount.(int) >= constants.PlayerMaxArrows {
			continue
		}
		center := geo.NewPoint(x, y)
		takers = append(takers, geo.NewCircle(center, player.radius()))
		if seconds > 0 {
			const speed = constants.MagnetArrowSpeedMetersPerSec * constants.PxPerMeter
			pulls = append(pulls, magnetPull{center: center, distance: speed * seconds})
		}
	}

	var changed []GameObject
	var solids []*geo.Polygon
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || !arrow.isLoose() {
			continue
		}
		if len(pulls) == 0 && (acting || arrow.lastClear == nil) {
			continue
		}
		if solids == nil {
			solids = solidPolygons(roomObjects)
		}
		moved := len(pulls) > 0 && arrow.followMagnet(nearestPull(arrow.position(), pulls), takers, solids)
		// The pull of this tick can have put it on its way
		if !acting && arrow.lastClear != nil {
			arrow.drop(solids)
			moved = true
		}
		if moved {
			changed = append(changed, arrow)
		}
	}
	return changed
}

// startMagnet gives the player a magnet from now on. For one that has a magnet already the time
// starts again. The caller must hold eventMutex.
func (p *PlayerGameObject) startMagnet(now time.Time) {
	p.startTimedEffect(constants.ItemKindMagnet, magnetDuration, now)
	p.magnetEnd = now.Add(magnetDuration)
	if p.magnetPulledAt.IsZero() {
		p.magnetPulledAt = now
	}
}

// spendMagnet returns for how long the player's magnet has acted since the last call, and
// whether it still acts.
func (p *PlayerGameObject) spendMagnet() (seconds float64, active bool) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	if p.magnetPulledAt.IsZero() {
		return 0, false
	}
	from, now := p.magnetPulledAt, p.clock.Now()
	if now.Before(p.magnetEnd) {
		p.magnetPulledAt = now
		return now.Sub(from).Seconds(), true
	}
	p.magnetPulledAt = time.Time{}
	return p.magnetEnd.Sub(from).Seconds(), false
}

// nearestPull returns the one of pulls, at least one, whose holder is nearest to point.
func nearestPull(point *geo.Point, pulls []magnetPull) magnetPull {
	nearest, least := pulls[0], math.Inf(1)
	for _, pull := range pulls {
		if distance := math.Hypot(pull.center.X-point.X, pull.center.Y-point.Y); distance < least {
			nearest, least = pull, distance
		}
	}
	return nearest
}

// isLoose reports whether the arrow lies there for anyone to pick up: it has landed for good and
// has no kind, so it is no mine, bomb arrow or black hole and does not wait to fly back.
func (a *ArrowGameObject) isLoose() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == "" && a.landedForGood()
}

// followMagnet moves a loose arrow straight towards the holder of a magnet, in short steps and
// through blocks, until it touches one of takers, the holder among them. It keeps the last place
// where the arrow was in none of solids. It reports whether the arrow moved.
func (a *ArrowGameObject) followMagnet(pull magnetPull, takers []*geo.Circle, solids []*geo.Polygon) bool {
	from := a.position()
	offX, offY := pull.center.X-from.X, pull.center.Y-from.Y
	length := math.Hypot(offX, offY)
	lastClear := a.lastClear
	if lastClear == nil || !insideAny(from, solids) {
		lastClear = from
	}
	at := from
	steps := max(1, int(math.Ceil(pull.distance/magnetStepPx)))
	for step := 1; step <= steps && !touchesPlayer(at, takers); step++ {
		part := pull.distance / length * float64(step) / float64(steps)
		at = geo.NewPoint(from.X+part*offX, from.Y+part*offY)
		if !insideAny(at, solids) {
			lastClear = at
		}
	}
	if at == from {
		return false
	}
	a.lastClear = lastClear
	a.landDir = nil
	a.setStates(map[string]interface{}{
		constants.StateX: at.X,
		constants.StateY: at.Y,
	})
	return true
}

// touchesPlayer reports whether a landed arrow at point touches one of players.
func touchesPlayer(point *geo.Point, players []*geo.Circle) bool {
	for _, player := range players {
		if math.Hypot(player.C.X-point.X, player.C.Y-point.Y) < player.R+constants.ArrowGroundedRadiusPx {
			return true
		}
	}
	return false
}

// drop lets an arrow fall that magnets have pulled, from where it is, or from the last clear
// place on its way if that is inside a block. Players can take it on its fall, which has no end
// where the room is open from top to bottom.
func (a *ArrowGameObject) drop(solids []*geo.Polygon) {
	at := a.position()
	if insideAny(at, solids) {
		at = a.lastClear
	}
	a.lastClear = nil
	// First, so that no player tick sees an arrow in flight that could hit it
	a.falling.Store(true)
	a.setStates(map[string]interface{}{
		constants.StateArrowGrounded:     false,
		constants.StateX:                 at.X,
		constants.StateY:                 at.Y,
		constants.StateDx:                0.0,
		constants.StateDy:                0.0,
		constants.StateLastLocUpdateTime: a.clock.Now(),
	})
}
