package game_objects

import (
	"log"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// ArrowGameObject represents an arrow in the game
type ArrowGameObject struct {
	*BaseGameObject
	SourcePlayer GameObject
	CreatedAt    time.Time
	wrapPosition func(float64, float64) (float64, float64)
	clock        Clock
	// roomEffects are those of the room of the player that shot the arrow, and may be nil
	roomEffects *RoomEffects
	// longMove is the way the arrow flew in its last tick if that was longer than
	// the arrow or had more than one part, as after a bounce, and nil otherwise.
	// Players on it may touch neither the arrow's old shape nor its new one. Player
	// ticks read it, and in a wall-clock room they can overlap the arrow's.
	longMove atomic.Pointer[[]flightLeg]
	// hitPlayerAt is the centre of the player the arrow hit, and nil if it has hit none.
	// Player ticks write it, and they can overlap when they do not go through the room.
	// ResolveBlasts and ResolveBlinks read it
	hitPlayerAt atomic.Pointer[geo.Point]
	// mineSince is when the arrow became a mine, and zero if it has not. Only ResolveBlasts
	// uses it
	mineSince time.Time
	// swapTarget is the player that a swap arrow hit, and nil if it has hit none. It is
	// written like hitPlayerAt, and ResolveSwaps reads it
	swapTarget atomic.Pointer[PlayerGameObject]
	// extra says that the arrow is one of the two that a split shot fires besides its
	// middle arrow, or lies in the place of one. It is set before the arrow enters the room
	extra bool
	// landedAt is the sim time at which the arrow landed, or at which it was made if it has not.
	// A fall after a magnet dropped it does not count. For a mine that has ended it is the end
	landedAt time.Time
	// way is the way a blink arrow has flown, one straight line for each tick. The arrow's
	// ticks write it, and ResolveBlinks reads it after them
	way []*geo.Line
	// shooterDeaths is how often the player that shot the arrow had died by then, and 0 for
	// another source. livingShooter reads it
	shooterDeaths int64
	// holeSince is when the arrow opened a black hole, and zero if it has not. holePulledAt is
	// when the hole last pulled arrows. Only ResolveBlackHoles uses them
	holeSince    time.Time
	holePulledAt time.Time
	// returnEnd is when a recall arrow ends its return to its shooter, and zero before it has
	// left for that. backAtShooter says that it has reached the shooter, and handBack, from the
	// next tick on, that ResolveRecalls gives it to the shooter
	returnEnd     time.Time
	backAtShooter bool
	handBack      bool
	// lastClear is the last place outside blocks on the way of an arrow that magnets pull, and
	// nil for one that none has pulled since it landed. Only ResolveMagnets uses it
	lastClear *geo.Point
	// landDir is the unit direction from the arrow's place to its point as it landed from a flight
	// of its own, and nil for one that did not, such as one a dying player dropped, or that a black
	// hole or a magnet has moved since. Its ticks write it, and ResolveCrumbles reads it after them
	landDir *geo.Point
	// falling says that the arrow falls from where a magnet dropped it, until the tick after it
	// landed. While it does, it hits nobody, and a player with room that it touches takes it.
	// Player ticks read it, and they can overlap the arrow's
	falling atomic.Bool
}

// flightLeg is a straight part of the way an arrow flew in one tick.
type flightLeg struct {
	line *geo.Line
	// bounced says that the arrow had bounced before it
	bounced bool
}

// NewArrowGameObject creates an arrow shot from source's position towards (toX, toY).
// powerRatio, from 0 to 1, sets its launch speed.
func NewArrowGameObject(
	id string,
	source GameObject,
	toX float64,
	toY float64,
	powerRatio float64,
	wrapPosition func(float64, float64) (float64, float64),
	clock Clock,
) *ArrowGameObject {
	base := NewBaseGameObject(id, constants.ObjectTypeArrow)
	x, exists := source.GetStateValue(constants.StateX)
	if !exists {
		log.Printf("Failed to get x position for arrow from source %s", source.GetID())
		return nil
	}
	y, exists := source.GetStateValue(constants.StateY)
	if !exists {
		log.Printf("Failed to get y position for arrow from source %s", source.GetID())
		return nil
	}

	base.SetState(constants.StateX, x)
	base.SetState(constants.StateY, y)

	// Clamp the power ratio to [0, 1]: a negative one would launch the arrow below
	// the minimum speed.
	powerRatio = math.Max(0, math.Min(powerRatio, 1))

	// The launch speed grows evenly with the power ratio
	const minSpeed = constants.ArrowMinLaunchSpeedMetersPerSec * constants.PxPerMeter
	const maxSpeed = constants.ArrowMaxLaunchSpeedMetersPerSec * constants.PxPerMeter
	launchSpeed := minSpeed + powerRatio*(maxSpeed-minSpeed)
	distanceX := toX - x.(float64)
	distanceY := toY - y.(float64)
	dx, dy := 0.0, 0.0
	// An arrow aimed at the shooter's own position has no direction; it starts at
	// rest rather than with a NaN velocity
	if distance := math.Sqrt(distanceX*distanceX + distanceY*distanceY); distance > 0 {
		dx = distanceX / distance * launchSpeed
		dy = distanceY / distance * launchSpeed
	}

	base.SetState(constants.StateDx, dx)
	base.SetState(constants.StateDy, dy)
	now := clock.Now()
	base.SetState(constants.StateLastLocUpdateTime, now)
	base.SetState(constants.StateArrowGrounded, false)
	base.SetState(constants.StateKind, "")
	base.SetState(constants.StateArmed, false)
	base.SetState(constants.StateReach, 0.0)

	var roomEffects *RoomEffects
	if player, ok := source.(*PlayerGameObject); ok {
		roomEffects = player.roomEffects
	}

	arrow := &ArrowGameObject{
		BaseGameObject: base,
		SourcePlayer:   source,
		CreatedAt:      now,
		landedAt:       now,
		wrapPosition:   wrapPosition,
		clock:          clock,
		roomEffects:    roomEffects,
	}
	if shooter, ok := source.(*PlayerGameObject); ok {
		arrow.shooterDeaths = shooter.deaths.Load()
	}
	return arrow
}

// landedLifetime is how long a landed arrow lies before it vanishes.
const landedLifetime = time.Duration(constants.ArrowLandedLifetimeSec * float64(time.Second))

// newDroppedArrowGameObject creates an arrow lying at rest at source's position,
// ready to be picked up.
func newDroppedArrowGameObject(
	id string,
	source GameObject,
	wrapPosition func(float64, float64) (float64, float64),
	clock Clock,
) *ArrowGameObject {
	arrow := NewArrowGameObject(id, source, 0, 0, 0, wrapPosition, clock)
	if arrow == nil {
		return nil
	}
	// Without the velocity of a shot
	arrow.SetState(constants.StateDx, 0.0)
	arrow.SetState(constants.StateDy, 0.0)
	arrow.SetState(constants.StateArrowGrounded, true)
	return arrow
}

func (a *ArrowGameObject) GetState() map[string]interface{} {
	state := a.BaseGameObject.GetState()

	// Include arrow owner ID
	if a.SourcePlayer != nil {
		state[constants.StateArrowOwner] = a.SourcePlayer.GetID()
	}

	if state[constants.StateArrowGrounded].(bool) {
		return state
	}

	// supplement with 'dir' based on dx, dy; an arrow at rest (aimed at the
	// shooter's own position, before its first tick) has no direction, and a NaN would make the state
	// impossible to encode as JSON
	dx := state[constants.StateDx].(float64)
	dy := state[constants.StateDy].(float64)
	if dx != 0 || dy != 0 {
		state[constants.StateDir] = math.Atan2(dy, dx)
	}
	return state
}

// expired reports whether the arrow has lain for its whole lifetime: landedLifetime, or
// splitExtraLifetime for an extra arrow of a split shot. The time goes on while a magnet moves
// or drops it. A mine does not expire: its time starts when it becomes an ordinary arrow.
func (a *ArrowGameObject) expired() bool {
	grounded, _ := a.GetStateValue(constants.StateArrowGrounded)
	if (!grounded.(bool) && !a.falling.Load()) || a.isMine() {
		return false
	}
	lifetime := landedLifetime
	if a.extra {
		lifetime = splitExtraLifetime
	}
	return a.clock.Now().Sub(a.landedAt) >= lifetime
}

func (a *ArrowGameObject) Handle(event *GameEvent, roomObjects []GameObject) *GameObjectHandleEventResult {
	switch event.EventType {
	case EventGameTick:
		return a.handleGameTick(event, roomObjects)
	}
	log.Printf("ArrowGameObject: Unexpected event: %v", event.EventType)
	// Base implementation does nothing
	return NewGameObjectHandleEventResult(false, nil)
}

func (a *ArrowGameObject) handleGameTick(event *GameEvent, roomObjects []GameObject) *GameObjectHandleEventResult {
	// Nobody picked it up in time
	if a.expired() {
		a.SetState(constants.StateDestroyed, true)
	}

	// Check if arrow is destroyed (e.g. from hitting a player)
	if destroyed, exists := a.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
		x, exists := a.GetStateValue(constants.StateDestroyedAtX)
		if !exists {
			x, _ = a.GetStateValue(constants.StateX)
		}
		y, exists := a.GetStateValue(constants.StateDestroyedAtY)
		if !exists {
			y, _ = a.GetStateValue(constants.StateY)
		}
		events := []*GameEvent{NewGameEvent(
			event.RoomID,
			EventObjectDestroyed,
			map[string]interface{}{
				"objectID": a.GetID(),
				"x":        x.(float64),
				"y":        y.(float64),
			},
			10,
			a,
		)}
		return NewGameObjectHandleEventResult(true, events)
	}

	now := a.clock.Now()
	// Check if arrow is grounded (e.g. from hitting a solid object)
	if grounded, exists := a.GetStateValue(constants.StateArrowGrounded); exists && grounded.(bool) {
		a.longMove.Store(nil)
		a.falling.Store(false)
		if !a.isRecall() {
			return NewGameObjectHandleEventResult(a.spendOnLanding(), nil)
		}
		if left, changed := a.waitToReturn(now, roomObjects); !left {
			return NewGameObjectHandleEventResult(changed, nil)
		}
	}

	var legs []flightLeg
	if a.isReturning() {
		var over bool
		if legs, over = a.flyBack(now, roomObjects); !over {
			a.recordMove(legs)
			return NewGameObjectHandleEventResult(true, nil)
		}
		// The return is over, and the arrow flies on from there for the rest of the tick
	}

	// Calculate the next location
	nextX, nextY, nextDx, nextDy, err := GetExtrapolatedPosition(a, now, a.roomEffects)
	if err != nil {
		log.Printf("Failed to extrapolate arrow position: %v", err)
		return NewGameObjectHandleEventResult(false, nil)
	}

	var grounded bool
	bounces := 0
	turnedSolid := false
	if a.isBouncy() {
		flight := a.flyBouncy(now, roomObjects)
		nextX, nextY, nextDx, nextDy = flight.x, flight.y, flight.dx, flight.dy
		grounded, legs, bounces = flight.landed, flight.legs, flight.bounces
	} else {
		if expiry, passes := a.passesBlocksUntil(); passes {
			nextX, nextY, turnedSolid, grounded = a.flyGhost(now, expiry, nextX, nextY, nextDx, nextDy, roomObjects)
		} else {
			// Stop at the first solid object in the way
			nextX, nextY, grounded = a.sweepTo(nextX, nextY, nextDx, nextDy, roomObjects)
		}
		legs = append(legs, flightLeg{line: geo.NewLine(a.position(), geo.NewPoint(nextX, nextY))})
	}

	if !grounded && isPastDestroyDistance(nextX, nextY) {
		a.SetState(constants.StateDestroyed, true)
		a.SetState(constants.StateDestroyedAtX, nextX)
		a.SetState(constants.StateDestroyedAtY, nextY)
		events := []*GameEvent{NewGameEvent(
			event.RoomID,
			EventObjectDestroyed,
			map[string]interface{}{
				"objectID": a.GetID(),
				"x":        nextX,
				"y":        nextY,
			},
			10,
			a,
		)}
		return NewGameObjectHandleEventResult(true, events)
	}

	a.recordMove(legs)
	if a.isBlink() {
		a.recordWay(nextX, nextY)
	}

	if grounded {
		falling := a.falling.Load()
		if !falling {
			a.landedAt = now
		}
		a.landDir = nil
		if speed := math.Hypot(nextDx, nextDy); speed > 0 {
			a.landDir = geo.NewPoint(nextDx/speed, nextDy/speed)
		}
		a.SetState(constants.StateArrowGrounded, true)
		if a.isBouncy() || falling {
			// It may have turned since the last direction that clients got
			a.SetState(constants.StateDir, math.Atan2(nextDy, nextDx))
		}
		nextDx = 0.0
		nextDy = 0.0
	}

	nextX, nextY = a.wrapPosition(nextX, nextY)

	a.SetState(constants.StateDx, nextDx)
	a.SetState(constants.StateDy, nextDy)
	a.SetState(constants.StateX, nextX)
	a.SetState(constants.StateY, nextY)
	a.SetState(constants.StateLastLocUpdateTime, now)
	if turnedSolid {
		a.SetState(constants.StateKind, "")
	}
	if bounces > 0 {
		// Last, so that no player tick sees the shooter in danger from the old location
		a.SetState(constants.StateBounces, bounces)
	}
	if grounded && a.longMove.Load() == nil {
		a.spendOnLanding()
	}

	return NewGameObjectHandleEventResult(true, nil)
}

// spendOnLanding makes a bouncy or split arrow that has landed an ordinary one, and reports
// whether it was one of those. After a long move that waits for the next tick: until then a
// player that handles a tick before the arrow can still catch it on its way.
func (a *ArrowGameObject) spendOnLanding() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	if kind != constants.ItemKindBouncy && kind != constants.ItemKindSplit {
		return false
	}
	a.SetState(constants.StateKind, "")
	return true
}

// sweepTo returns the position the arrow reaches on a straight line to
// (nextX, nextY), where its velocity becomes (nextDx, nextDy), and whether a solid
// object among roomObjects stopped it there.
//
// The line is checked in steps of at most the arrow's length, so that a long tick
// cannot carry the arrow through a wall. Before the last step the arrow points
// along the line rather than along its next velocity: each step's shape then
// reaches the next step, with no gap between them.
func (a *ArrowGameObject) sweepTo(nextX, nextY, nextDx, nextDy float64, roomObjects []GameObject) (float64, float64, bool) {
	// GetExtrapolatedPosition has checked that x and y exist
	startX, _ := a.GetStateValue(constants.StateX)
	startY, _ := a.GetStateValue(constants.StateY)
	moveX, moveY := nextX-startX.(float64), nextY-startY.(float64)
	solids := solidPolygons(roomObjects)

	steps := max(1, int(math.Ceil(math.Hypot(moveX, moveY)/constants.ArrowLengthPx)))
	for step := 1; step < steps; step++ {
		part := float64(step) / float64(steps)
		x, y := startX.(float64)+part*moveX, startY.(float64)+part*moveY
		if isPastDestroyDistance(x, y) {
			return x, y, false
		}
		if touchesAny(a.getBoundingShapeFor(x, y, moveX, moveY), solids) {
			return x, y, true
		}
	}
	return nextX, nextY, touchesAny(a.getBoundingShapeFor(nextX, nextY, nextDx, nextDy), solids)
}

// livingShooter returns the player that shot the arrow, or nil if there is none any more: it
// has died since it shot, also if it has respawned, or has left the room.
func (a *ArrowGameObject) livingShooter(roomObjects []GameObject) *PlayerGameObject {
	shooter, ok := a.SourcePlayer.(*PlayerGameObject)
	if !ok || !slices.Contains(roomObjects, GameObject(shooter)) {
		return nil
	}
	if _, _, alive := shooter.Location(); !alive || shooter.deaths.Load() != a.shooterDeaths {
		return nil
	}
	return shooter
}

// position returns the arrow's stored position.
func (a *ArrowGameObject) position() *geo.Point {
	x, _ := a.GetStateValue(constants.StateX)
	y, _ := a.GetStateValue(constants.StateY)
	return geo.NewPoint(x.(float64), y.(float64))
}

// recordMove sets longMove for a flight along legs, before the room wrap. An arrow that stayed
// where it was has none.
func (a *ArrowGameObject) recordMove(legs []flightLeg) {
	if len(legs) == 0 {
		a.longMove.Store(nil)
		return
	}
	if len(legs) == 1 {
		from, to := legs[0].line.A, legs[0].line.B
		if math.Hypot(to.X-from.X, to.Y-from.Y) <= constants.ArrowLengthPx {
			a.longMove.Store(nil)
			return
		}
	}
	a.longMove.Store(&legs)
}

// passedThrough reports whether the arrow's last move, if longMove has it, crossed the
// shape of player, and where. Of the player that shot the arrow only the part after the
// first bounce counts, unless a magnet dropped the arrow. It is false for a destroyed arrow,
// which has already hit something.
func (a *ArrowGameObject) passedThrough(player *PlayerGameObject, shape geo.Shape) (bool, []*geo.Point) {
	legs := a.longMove.Load()
	if legs == nil {
		return false, nil
	}
	if destroyed, exists := a.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
		return false, nil
	}
	for _, leg := range *legs {
		if a.SourcePlayer == player && !leg.bounced && !a.falling.Load() {
			continue
		}
		if crosses, points := leg.line.CollidesWith(shape); crosses {
			return true, points
		}
	}
	return false, nil
}

// landedForGood reports whether the arrow lies on a block and can no longer turn out to have
// hit or been caught by a player on its way there. Players that handle a tick before the
// arrow see a long move one tick later.
func (a *ArrowGameObject) landedForGood() bool {
	// One that hit a player, was caught or left the room
	if destroyed, exists := a.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
		return false
	}
	grounded, _ := a.GetStateValue(constants.StateArrowGrounded)
	return grounded.(bool) && a.longMove.Load() == nil
}

// touchesAny reports whether shape collides with any of solids.
func touchesAny(shape geo.Shape, solids []*geo.Polygon) bool {
	for _, solid := range solids {
		if collides, _ := shape.CollidesWith(solid); collides {
			return true
		}
	}
	return false
}

// isPastDestroyDistance reports whether (x, y) is so far outside the room that an
// arrow there is destroyed.
func isPastDestroyDistance(x, y float64) bool {
	return x < -1*constants.ArrowDestroyDistancePx ||
		x > constants.RoomSizePixelsX+constants.ArrowDestroyDistancePx ||
		y < -1*constants.ArrowDestroyDistancePx ||
		y > constants.RoomSizePixelsY+constants.ArrowDestroyDistancePx
}

func (a *ArrowGameObject) ReportCollision(source GameObject, collidedAtX float64, collidedAtY float64) {
	// a.Mutex.Lock() // TODO will this deadlock?
	// defer a.Mutex.Unlock()
	a.SetState(constants.StateDestroyed, true)
	a.SetState(constants.StateDestroyedAtX, collidedAtX)
	a.SetState(constants.StateDestroyedAtY, collidedAtY)
}

func (a *ArrowGameObject) GetBoundingShape() geo.Shape {
	x, exists := a.GetStateValue(constants.StateX)
	if !exists {
		log.Printf("ArrowGameObject.GetBoundingShape: Failed to get x position for arrow: %v", a.GetState())
		return nil
	}
	y, exists := a.GetStateValue(constants.StateY)
	if !exists {
		log.Printf("ArrowGameObject.GetBoundingShape: Failed to get y position for arrow: %v", a.GetState())
		return nil
	}
	dx, exists := a.GetStateValue(constants.StateDx)
	if !exists {
		log.Printf("ArrowGameObject.GetBoundingShape: Failed to get dx for arrow: %v", a.GetState())
		return nil
	}
	dy, exists := a.GetStateValue(constants.StateDy)
	if !exists {
		log.Printf("ArrowGameObject.GetBoundingShape: Failed to get dy for arrow: %v", a.GetState())
		return nil
	}

	return a.getBoundingShapeFor(x.(float64), y.(float64), dx.(float64), dy.(float64))
}

func (a *ArrowGameObject) getBoundingShapeFor(x float64, y float64, dX float64, dY float64) geo.Shape {

	if grounded, exists := a.GetStateValue(constants.StateArrowGrounded); exists && grounded.(bool) {
		return geo.NewCircle(geo.NewPoint(x, y), constants.ArrowGroundedRadiusPx)
	}

	speed := math.Sqrt(dX*dX + dY*dY)
	if speed == 0 {
		// An arrow at rest has no direction to orient a line along (normalizing
		// would give NaN), so treat it like a grounded arrow
		return geo.NewCircle(geo.NewPoint(x, y), constants.ArrowGroundedRadiusPx)
	}
	dXNorm := dX / speed
	dYNorm := dY / speed
	p0 := geo.NewPoint(x, y)
	p1 := geo.NewPoint(
		x+dXNorm*constants.ArrowLengthPx,
		y+dYNorm*constants.ArrowLengthPx,
	)
	return geo.NewLine(p0, p1)
}

// GetProperty returns the game object's properties
func (a *ArrowGameObject) GetProperty(key GameObjectProperty) (interface{}, bool) {
	switch key {
	case GameObjectPropertyMassKg:
		if grounded, exists := a.GetStateValue(constants.StateArrowGrounded); exists && grounded.(bool) {
			return nil, false
		}
		return constants.ArrowMassKg, true
	default:
		return nil, false
	}
}

func (a *ArrowGameObject) GetEventTypes() []EventType {
	return []EventType{
		EventGameTick,
	}
}
