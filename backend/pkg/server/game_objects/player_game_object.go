package game_objects

import (
	"log"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"

	"github.com/google/uuid"
)

// PlayerGameObject represents a player in the game
type PlayerGameObject struct {
	*BaseGameObject
	Name  string
	Token string
	// eventMutex makes the player handle one event at a time. Handle, GetState, Reset and
	// the steps of ResolveStomps hold it from start to end, so nothing works on a state
	// an event is halfway through writing. The room's simulation lock already keeps its
	// events apart; this also covers reads that do not take that lock. It guards the
	// fields below it. A holder must not call GetState of this or any other player, and
	// must not take the room's simulation lock or its LockObject.
	eventMutex sync.Mutex
	// respawnDeadline is the sim time at or after which a dead player respawns,
	// on the first game tick that sees it. respawnPending says whether it is set.
	respawnDeadline time.Time
	respawnPending  bool
	// deaths counts the player's deaths, so that an arrow can tell whether its shooter has
	// died since it was shot. It is atomic, and eventMutex does not guard it
	deaths atomic.Int64
	// team is the player's team in a match room or a stepped room with teams, and NoTeam
	// otherwise (see CanHarm).
	// It is atomic, and eventMutex does not guard it
	team atomic.Int64
	// nextTeam is the team the player goes to at the start of the next round, and NoTeam when it
	// stays on its team (see QueueTeam). The room's simulation lock guards it
	nextTeam int
	// respawns says whether a death now leads to a respawn. With nil it always does
	respawns func() bool
	// held is the movement keys the player holds down
	held heldKeys
	// inCountdown says that the player waits for the countdown of a round to end and cannot act
	inCountdown bool
	// onGround says that the player's stored location is at rest on a solid, so it
	// is not falling between ticks.
	onGround bool
	// dashing says that the player dashes until dashEnd, or did when its last event ended
	dashing bool
	dashEnd time.Time
	// kicking says that the player cannot steer until kickEnd after a wall jump, or could
	// not when its last event ended
	kicking bool
	kickEnd time.Time
	// lastWall is the side of the wall the player last kicked off since it landed
	lastWall wallSide
	// lastWrap is the way the player last wrapped across the top or bottom edge since it
	// landed or was placed somewhere new
	lastWrap wrapWay
	// fellOutAt is when the player last wrapped across the lower edge, to the top of the room. It is
	// zero if it has not since it was placed somewhere new, or since ResolveLava looked
	fellOutAt time.Time
	// thrown says that a giant's landing threw the player up (see playerMotion)
	thrown bool
	// catching says that the catch window is open until catchEnd, or was when the last tick ended
	catching bool
	catchEnd time.Time
	// stompCheck is where the player was at the room's last stomp check (ResolveStomps).
	// It is nil if the player was dead then, or has been moved to another place since, as by
	// a respawn, a room wrap, a swap or a blink.
	stompCheck *stompCheckpoint
	// shieldGraceEnd is the sim time until which the player cannot die, after its shield popped
	shieldGraceEnd time.Time
	// pullDx and pullDy are the velocity that black holes have given the player, on top of the
	// one in its state, and pulledAt is when they last moved it by that (ResolveBlackHoles).
	// pulledAt is zero while no hole pulls it
	pullDx, pullDy float64
	pulledAt       time.Time
	// magnetEnd is when the player's magnet stops acting, and magnetPulledAt when it last pulled
	// arrows (ResolveMagnets). magnetPulledAt is zero without a magnet
	magnetEnd      time.Time
	magnetPulledAt time.Time
	// lastShimmer is the last one of the player's cloak. Its time is zero from when the player takes
	// a cloak until the end of that tick
	lastShimmer shimmer
	// shakeAt is where the player, as a giant, has landed hard since the last ResolveShakes, and
	// nil if it has not
	shakeAt *geo.Point
	// potato is the hot potato that the player holds, or nil. Nobody can give it one until
	// potatoSafeUntil, after it passed one on (ResolveHotPotatoes)
	potato          *hotPotato
	potatoSafeUntil time.Time
	// actionCounts is what the player has done since the room last cleared its stats
	actionCounts ActionCounts

	getRespawnLocation func() (float64, float64)
	wrapPosition       func(float64, float64) (float64, float64)
	respawnTimeSec     float64
	clock              Clock
	// roomEffects are those of the player's room, and nil for a player outside one
	roomEffects *RoomEffects
}

// NewPlayerGameObject creates a new PlayerGameObject with default respawn time
func NewPlayerGameObject(
	id string,
	name string,
	token string,
	getRespawnLocation func() (float64, float64),
	wrapPosition func(float64, float64) (float64, float64),
	clock Clock,
) *PlayerGameObject {
	return NewPlayerGameObjectWithRespawnTime(id, name, token, getRespawnLocation, wrapPosition, constants.PlayerRespawnTimeSec, clock)
}

// NewPlayerGameObjectWithRespawnTime creates a new PlayerGameObject with configurable respawn time.
// The player reads simulation time from clock, the sim clock of the room it belongs to.
func NewPlayerGameObjectWithRespawnTime(
	id string,
	name string,
	token string,
	getRespawnLocation func() (float64, float64),
	wrapPosition func(float64, float64) (float64, float64),
	respawnTimeSec float64,
	clock Clock,
) *PlayerGameObject {
	base := NewBaseGameObject(id, constants.ObjectTypePlayer)
	player := &PlayerGameObject{
		BaseGameObject:     base,
		Name:               name,
		Token:              token,
		getRespawnLocation: getRespawnLocation,
		wrapPosition:       wrapPosition,
		respawnTimeSec:     respawnTimeSec,
		clock:              clock,
	}
	player.SetState(constants.StateID, id)
	player.SetState(constants.StateName, name)
	respawnX, respawnY := getRespawnLocation()
	player.SetState(constants.StateX, respawnX)      // Starting X position
	player.SetState(constants.StateY, respawnY)      // Starting Y position
	player.SetState(constants.StateDx, 0.0)          // X velocity
	player.SetState(constants.StateDy, 0.0)          // Y velocity
	player.SetState(constants.StateDir, math.Pi*3/2) // Point upward
	player.SetState(constants.StateLastLocUpdateTime, clock.Now())
	player.SetState(constants.StateRadius, constants.PlayerRadius)         // Player radius
	player.SetState(constants.StateHealth, constants.PlayerStartingHealth) // Player health
	player.SetState(constants.StateDead, false)                            // Player is not dead
	player.SetState(constants.StateShooting, false)                        // Player is not shooting
	player.SetState(constants.StateJumpCount, 0)
	player.SetState(constants.StateArrowCount, constants.PlayerStartingArrows) // Starting arrows
	player.SetState(constants.StateItem, "")                                   // No item
	player.clearEffects()
	// A cooldown that ends now: no shot cooldown is active
	player.SetState(constants.StateShotCooldownUntil, float64(clock.Now().UnixMilli()))
	player.SetState(constants.StateDashCooldownUntil, float64(clock.Now().UnixMilli()))
	player.SetState(constants.StateCatchCooldownUntil, float64(clock.Now().UnixMilli()))

	return player
}

// Handle processes events for the player
func (p *PlayerGameObject) Handle(event *GameEvent, roomObjects []GameObject) *GameObjectHandleEventResult {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	// A dead player respawns on the first game tick at or after its respawn deadline.
	// This check comes before the dead-player early return below.
	if event.EventType == EventGameTick && p.respawnIfDue() {
		// The respawn is this tick's state change; send it to the client
		return NewGameObjectHandleEventResult(true, nil)
	}

	// Skip event handling if player is dead
	dead, exists := p.GetStateValue(constants.StateDead)
	if exists && dead.(bool) {
		return NewGameObjectHandleEventResult(false, nil)
	}

	if p.inCountdown && p.dropInCountdown(event) {
		return NewGameObjectHandleEventResult(false, nil)
	}

	stateChanged := false
	var raisedEvents []*GameEvent = nil
	switch event.EventType {
	case EventPlayerKeyInput:
		stateChanged, raisedEvents = p.handlePlayerKeyInput(event, roomObjects)
	case EventPlayerKeysReleased:
		stateChanged, raisedEvents = p.handlePlayerKeysReleased(event, roomObjects)
	case EventPlayerClickInput:
		stateChanged, raisedEvents = p.handlePlayerClickInput(event)
	case EventPlayerDirection:
		stateChanged, raisedEvents = p.handlePlayerDirection(event)
	case EventGameTick:
		stateChanged, raisedEvents = p.handleGameTick(event, roomObjects)
	}

	return NewGameObjectHandleEventResult(stateChanged, raisedEvents)
}

// GetState returns the current state of the game object
func (p *PlayerGameObject) GetState() map[string]interface{} {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	result := p.BaseGameObject.GetState()
	// Extrapolate without updating state, and without solids: the next tick stops at those
	now := p.clock.Now()
	motion := p.moveTo(now, nil)
	result[constants.StateX] = motion.x
	result[constants.StateY] = motion.y
	result[constants.StateRadius] = motion.radius
	result[constants.StateDx] = motion.dx
	result[constants.StateDy] = motion.dy
	result[constants.StateDashing] = motion.dashing
	result[constants.StateCatching] = p.catchOpen(now)
	if p.onGround {
		// The ground holds the player up. Clients keep extrapolating from this state
		// until the next update, so a trace of gravity would draw it in the floor.
		result[constants.StateDy] = 0.0
	}
	result[constants.StateEffects] = p.effectsAt(now)
	// This is the true state, also of a cloaked player: see CloakedState
	result[constants.StateCloaked] = false
	return result
}

// Location returns the player's stored position, as of its last event, and whether it
// is alive. Unlike GetState it does not wait for the event the player is handling, so
// a player that is handling one itself may call it.
func (p *PlayerGameObject) Location() (x, y float64, alive bool) {
	p.Mutex.RLock()
	defer p.Mutex.RUnlock()
	return p.State[constants.StateX].(float64), p.State[constants.StateY].(float64), !p.State[constants.StateDead].(bool)
}

// handlePlayerKeyInput processes player key input events
func (p *PlayerGameObject) handlePlayerKeyInput(event *GameEvent, roomObjects []GameObject) (bool, []*GameEvent) {
	// Check if this event is for this player
	playerID, ok := event.Data["playerId"].(string)
	if !ok || playerID != p.GetID() {
		return false, nil
	}

	key, ok := event.Data["key"].(string)
	if !ok {
		log.Printf("Invalid key type: %T", event.Data["key"])
		return false, nil
	}

	isDown, ok := event.Data["isDown"].(bool)
	if !ok {
		log.Printf("Invalid isDown type: %T", event.Data["isDown"])
		return false, nil
	}

	// Move the player up to now before changing its velocity, stopping at walls
	now := p.clock.Now()
	motion := p.moveTo(now, roomObjects)
	// The next tick starts from this position and may not see this landing
	p.settle(motion)

	key = strings.ToUpper(key)
	steeredBefore := p.held.directionX()
	p.held.set(key, isDown)

	// Update velocity based on key event
	switch key {
	case "W": // Jump
		if isDown {
			motion.jump(now)
		}
	case "S": // Fast-fall
		// Never slows a faster fall, and costs no air move
		if isDown && !motion.dashing && !motion.resting() {
			motion.dy = math.Max(motion.dy, constants.PlayerJumpSpeedMetersPerSec*constants.PxPerMeter)
			motion.thrown = false
		}
	case "A", "D": // Left and right
		// A repeated press sets the velocity again: a wall may have stopped the player
		if motion.steerable() && (isDown || p.held.directionX() != steeredBefore) {
			motion.dx = p.walkVelocity()
		}
	case "SPACE": // Dash
		if isDown {
			p.startDash(motion, now)
		}
	}

	p.storeMotion(motion, now)

	return true, p.collisionEvents(event.RoomID, motion)
}

// walkVelocity returns the horizontal velocity the held keys give a player that can steer.
func (p *PlayerGameObject) walkVelocity() float64 {
	return p.held.directionX() * constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
}

// handlePlayerKeysReleased releases every key the player holds. A player that can steer
// stops walking.
func (p *PlayerGameObject) handlePlayerKeysReleased(event *GameEvent, roomObjects []GameObject) (bool, []*GameEvent) {
	// Check if this event is for this player
	playerID, ok := event.Data["playerId"].(string)
	if !ok || playerID != p.GetID() {
		return false, nil
	}

	now := p.clock.Now()
	motion := p.moveTo(now, roomObjects)
	p.settle(motion)
	p.held = heldKeys{}
	if motion.steerable() {
		motion.dx = p.walkVelocity()
	}
	p.storeMotion(motion, now)

	return true, p.collisionEvents(event.RoomID, motion)
}

// collisionEvents returns a collision event for each point where a solid object
// stopped the player during motion.
func (p *PlayerGameObject) collisionEvents(roomID string, motion *playerMotion) []*GameEvent {
	var events []*GameEvent
	for _, point := range motion.hits {
		events = append(events, NewGameEvent(
			roomID,
			EventObjectCollision,
			map[string]interface{}{
				"x": point.X,
				"y": point.Y,
			},
			1,
			p,
		))
	}
	return events
}

func (p *PlayerGameObject) handlePlayerClickInput(event *GameEvent) (bool, []*GameEvent) {
	// Check if this event is for this player
	playerID, ok := event.Data["playerId"].(string)
	if !ok || playerID != p.GetID() {
		return false, nil
	}

	// left click
	if event.Data["isDown"].(bool) && event.Data["button"].(int) == 0 {
		// Check if already shooting
		shooting, exists := p.GetStateValue(constants.StateShooting)
		if exists && shooting.(bool) {
			return false, nil
		}

		// Check if we have arrows
		arrowCount, exists := p.GetStateValue(constants.StateArrowCount)
		if !exists || arrowCount.(int) <= 0 {
			return false, nil
		}

		// A press during a shot cooldown is dropped
		if p.shotCooldownActive() {
			return false, nil
		}

		// if the x is within the room bounds, start shooting
		x := event.Data["x"].(float64)
		y := event.Data["y"].(float64)
		if x < 0 || x > constants.RoomSizePixelsX || y < 0 || y > constants.RoomSizePixelsY {
			return false, nil
		}

		// Start shooting, which ends a catch window but not its cooldown
		p.catching = false
		p.SetState(constants.StateShooting, true)
		p.SetState(constants.StateShootingStartTime, float64(p.clock.Now().UnixMilli()))
		return true, nil
	}

	// left release
	if !event.Data["isDown"].(bool) && event.Data["button"].(int) == 0 {
		// if shooting, fire an arrow
		if shooting, exists := p.GetStateValue(constants.StateShooting); exists && shooting.(bool) {
			// stop shooting
			p.SetState(constants.StateShooting, false)
			// Double heck if we have arrows
			arrowCount, exists := p.GetStateValue(constants.StateArrowCount)
			if !exists {
				log.Printf("Player %s has no arrow count state", p.GetID())
				return false, nil
			}
			if arrowCount.(int) <= 0 {
				return false, nil
			}

			p.SetState(constants.StateArrowCount, arrowCount.(int)-1) // Decrement arrow count
			// A shot that fires starts a shot cooldown, one for all the arrows of a split shot
			p.SetState(constants.StateShotCooldownUntil, float64(p.clock.Now().UnixMilli()+shotCooldownMs))

			// create an arrow
			startTimeMs, _ := p.GetStateValue(constants.StateShootingStartTime)
			elapsedSec := float64(p.clock.Now().UnixMilli()-int64(startTimeMs.(float64))) / 1000.0
			powerRatio := math.Min(elapsedSec/constants.ArrowMaxPowerTimeSec, 1.0)
			xClick := event.Data["x"].(float64)
			yClick := event.Data["y"].(float64)
			arrow := NewArrowGameObject(uuid.New().String(), p, xClick, yClick, powerRatio, p.wrapPosition, p.clock)
			// The arrow item a player holds gives the arrow its power
			arrows := []*ArrowGameObject{arrow}
			if held := p.heldItem(); itemTypeOf(held) == ItemTypeArrow {
				arrow.SetState(constants.StateKind, held)
				p.SetState(constants.StateItem, "")
				if held == constants.ItemKindSplit {
					arrows = append(arrows, splitExtras(arrow)...)
				}
			}
			p.actionCounts.ArrowsShot++
			p.endCloak()
			var created []*GameEvent
			for _, shot := range arrows {
				created = append(created, p.arrowCreated("", shot))
			}
			return true, created
		}
		return false, nil
	}

	// right click; its release does nothing
	if event.Data["isDown"].(bool) && event.Data["button"].(int) == 2 {
		// if right click, stop shooting
		if shooting, exists := p.GetStateValue(constants.StateShooting); exists && shooting.(bool) {
			p.SetState(constants.StateShooting, false)
			return true, nil
		}
		// otherwise, catch arrows
		return p.startCatch(p.clock.Now()), nil
	}
	return false, nil
}

func (p *PlayerGameObject) handlePlayerDirection(event *GameEvent) (bool, []*GameEvent) {
	// Check if this event is for this player
	playerID, ok := event.Data["playerId"].(string)
	if !ok || playerID != p.GetID() {
		return false, nil
	}

	direction, ok := event.Data["direction"].(float64)
	if !ok {
		log.Printf("Invalid direction type: %T", event.Data["direction"])
		return false, nil
	}

	p.SetState(constants.StateDir, direction)
	return true, nil
}

func (p *PlayerGameObject) handleGameTick(event *GameEvent, roomObjects []GameObject) (bool, []*GameEvent) {
	stateChanged := false

	now := p.clock.Now()
	motion := p.moveTo(now, roomObjects)
	raisedEvents := p.collisionEvents(event.RoomID, motion)
	playerShape := geo.NewCircle(geo.NewPoint(motion.x, motion.y), motion.radius)

	x, exists := p.GetStateValue(constants.StateX)
	if !exists {
		log.Printf("Player %s has no x state", p.GetID())
		return false, nil
	}
	y, exists := p.GetStateValue(constants.StateY)
	if !exists {
		log.Printf("Player %s has no y state", p.GetID())
		return false, nil
	}
	dx, exists := p.GetStateValue(constants.StateDx)
	if !exists {
		log.Printf("Player %s has no dx state", p.GetID())
		return false, nil
	}
	dy, exists := p.GetStateValue(constants.StateDy)
	if !exists {
		log.Printf("Player %s has no dy state", p.GetID())
		return false, nil
	}

	died := false

	// Check for collisions with other objects (moveTo has handled the solid ones)
	for _, obj := range roomObjects {
		if died {
			// One death per tick, also when the player has respawned already
			break
		}

		if obj.GetID() == p.GetID() {
			continue
		}

		if isSolid, exists := obj.GetProperty(GameObjectPropertyIsSolid); exists && isSolid.(bool) {
			continue
		}

		// An arrow that has been used stays in the room until its next tick
		if destroyed, exists := obj.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
			continue
		}

		otherShape := obj.GetBoundingShape()
		if otherShape == nil {
			continue
		}

		collides, collisionPoints := otherShape.CollidesWith(playerShape)
		if !collides && motion.isGiant() {
			collides, collisionPoints = motion.encloses(otherShape)
		}
		passed, passedPoints := p.passedBy(obj, playerShape)
		if passed {
			collisionPoints = passedPoints
		}
		if !collides && !passed {
			continue
		}

		// Use or be hit by an arrow, or take an item
		objType := obj.GetObjectType()
		switch objType {
		case constants.ObjectTypeArrow:
			// A landed arrow is picked up, unless it flew through the player on its way. One that a
			// magnet dropped is too, on its fall: it may never land where the room has no ground
			grounded, exists := obj.GetStateValue(constants.StateArrowGrounded)
			if (exists && grounded.(bool) && !passed) || obj.(*ArrowGameObject).falling.Load() {
				// A bomb arrow explodes, and a blink arrow moves its shooter, before anyone can pick
				// it up, and nobody can pick up a mine, a black hole arrow, open or not yet, or a recall
				// arrow that is about to fly back
				if arrow := obj.(*ArrowGameObject); arrow.isBomb() || arrow.isMine() || arrow.isBlink() || arrow.isBlackHole() || arrow.isRecall() {
					continue
				}
				// Pick up arrow if we have room
				if arrowCount, exists := p.GetStateValue(constants.StateArrowCount); exists && arrowCount.(int) < constants.PlayerMaxArrows {
					p.SetState(constants.StateArrowCount, arrowCount.(int)+1)
					p.actionCounts.ArrowPickups++
					// Mark arrow as destroyed
					obj.SetState(constants.StateDestroyedAtX, collisionPoints[0].X)
					obj.SetState(constants.StateDestroyedAtY, collisionPoints[0].Y)
					obj.SetState(constants.StateDestroyed, true)
					stateChanged = true
				}
			} else {
				// Check if the arrow was shot by another player, or came back to this one
				if arrow := obj.(*ArrowGameObject); arrow.canHit(p) {
					if p.catchOpen(now) {
						raisedEvents = append(raisedEvents, p.catchArrow(event.RoomID, arrow, collisionPoints[0], now))
						stateChanged = true
						continue
					}

					if arrow.isSwap() {
						raisedEvents = append(raisedEvents, p.hitBySwapArrow(event.RoomID, arrow, collisionPoints[0]))
						stateChanged = true
						continue
					}

					// Handle regular arrow collision (damage)
					arrow.hitPlayerAt.Store(geo.NewPoint(motion.x, motion.y))
					if absorbed, shieldEvents := p.absorbArrow(event.RoomID, arrow, collisionPoints[0], motion.x, motion.y, now); absorbed {
						raisedEvents = append(raisedEvents, shieldEvents...)
						stateChanged = true
						continue
					}
					// Before the death, which can respawn the player with new arrows at once
					arrowCount, _ := p.GetStateValue(constants.StateArrowCount)
					p.handleDeath()
					died = true

					// Create a grounded arrow if the player has any. In the place of a black hole
					// arrow one always lies, which is the hole
					if arrowCount.(int) > 0 || arrow.isBlackHole() {
						raisedEvents = append(raisedEvents, p.replaceArrow(event.RoomID, arrow))
					}

					// Mark arrow as destroyed
					obj.SetState(constants.StateDestroyedAtX, collisionPoints[0].X)
					obj.SetState(constants.StateDestroyedAtY, collisionPoints[0].Y)
					obj.SetState(constants.StateDestroyed, true)

					// Get the killer's player ID from the arrow source. A player killed by its
					// own arrow gets no kill for that
					killerID := ""
					if arrow.SourcePlayer != nil {
						killerID = arrow.SourcePlayer.GetID()
					}

					raisedEvents = append(raisedEvents, p.diedEvent(event.RoomID, killerID, "", motion.x, motion.y))
					stateChanged = true
				}
			}
		case constants.ObjectTypeItem:
			if taken := p.takeItem(event.RoomID, obj.(*ItemGameObject), now); taken != nil {
				motion.wearBoots(p.featherBoots(now))
				raisedEvents = append(raisedEvents, taken)
				stateChanged = true
			}
		}
	}

	if x.(float64) != motion.x || y.(float64) != motion.y ||
		dx.(float64) != motion.dx || dy.(float64) != motion.dy ||
		motion.dx != 0 || motion.dy != 0 {
		stateChanged = true
	}

	if motion.onGround {
		// Report a resting player too: live bots decide only when a state update
		// arrives, so a room where everyone stands still must keep sending them.
		stateChanged = true
	}

	// Update location state
	if !died {
		p.settle(motion)
		if giant, _ := p.timedEffect(constants.ItemKindGiant, now); giant {
			p.grow(motion)
		}
		p.storeMotion(motion, now)
	}

	if p.catching && !p.catchOpen(now) {
		p.catching = false
		stateChanged = true
	}

	if p.breakOverchargedShot(now) {
		stateChanged = true
	}

	if p.expireEffects(now) {
		stateChanged = true
	}

	// Last, so that it shows where the tick put the player
	if p.shimmerIfDue(now) {
		stateChanged = true
	}

	return stateChanged, raisedEvents
}

// overchargeBreakMs is how long after the press a held shot breaks: full charge
// plus the over-charge allowance, in milliseconds.
const overchargeBreakMs = int64((constants.ArrowMaxPowerTimeSec + constants.ArrowOverchargeBreakSec) * 1000)

// breakCooldownMs is the length of the shot cooldown after a break, in milliseconds.
const breakCooldownMs = int64(constants.ArrowBreakCooldownSec * 1000)

// shotCooldownMs is the length of the shot cooldown after a release that fires, in milliseconds.
const shotCooldownMs = int64(constants.ArrowShotCooldownSec * 1000)

// breakOverchargedShot breaks the player's shot if it has been held for
// overchargeBreakMs or longer at now: the player stops shooting with no arrow
// fired and no arrow lost, and a shot cooldown starts. It reports whether the
// shot broke.
func (p *PlayerGameObject) breakOverchargedShot(now time.Time) bool {
	shooting, exists := p.GetStateValue(constants.StateShooting)
	if !exists || !shooting.(bool) {
		return false
	}
	startTimeMs, exists := p.GetStateValue(constants.StateShootingStartTime)
	if !exists {
		return false
	}
	nowMs := now.UnixMilli()
	if nowMs-int64(startTimeMs.(float64)) < overchargeBreakMs {
		return false
	}
	p.SetState(constants.StateShooting, false)
	p.SetState(constants.StateShotCooldownUntil, float64(nowMs+breakCooldownMs))
	return true
}

// shotCooldownActive reports whether the sim clock reads earlier than the end of
// the player's shot cooldown.
func (p *PlayerGameObject) shotCooldownActive() bool {
	until, exists := p.GetStateValue(constants.StateShotCooldownUntil)
	if !exists {
		return false
	}
	return float64(p.clock.Now().UnixMilli()) < until.(float64)
}

// passedBy reports whether obj is an arrow that flew through shape, the player's, on a long
// move in its last tick when it could hit the player or, dropped by a magnet, be picked up by
// it, and where. The arrow may have landed since.
func (p *PlayerGameObject) passedBy(obj GameObject, shape geo.Shape) (bool, []*geo.Point) {
	arrow, ok := obj.(*ArrowGameObject)
	if !ok {
		return false, nil
	}
	return arrow.passedThrough(p, shape)
}

// dropArrow returns the event that puts an arrow on the ground at the player's stored
// location. It does not change the player's arrow count.
func (p *PlayerGameObject) dropArrow(roomID string) *GameEvent {
	return p.arrowCreated(roomID, newDroppedArrowGameObject(uuid.New().String(), p, p.wrapPosition, p.clock))
}

// arrowCreated returns the event that puts an arrow of the player into the room.
func (p *PlayerGameObject) arrowCreated(roomID string, arrow *ArrowGameObject) *GameEvent {
	return NewGameEvent(
		roomID,
		EventObjectCreated,
		map[string]interface{}{
			"type":   constants.ObjectTypeArrow,
			"object": arrow,
		},
		1,
		p,
	)
}

// diedEvent returns the event that says that the player died at (x, y). It names cause unless
// that is empty.
func (p *PlayerGameObject) diedEvent(roomID, killerID, cause string, x, y float64) *GameEvent {
	data := map[string]interface{}{
		"objectID": p.GetID(),
		"killerID": killerID,
		"x":        x,
		"y":        y,
	}
	if cause != "" {
		data["cause"] = cause
	}
	return NewGameEvent(roomID, EventPlayerDied, data, 10, p)
}

func (p *PlayerGameObject) handleDeath() {
	p.deaths.Add(1)
	p.SetState(constants.StateDead, true)
	p.held = heldKeys{}
	p.dashing = false
	p.kicking = false
	p.clearCatch()
	p.dropPull()
	// A shot held through death is gone: no arrow, no arrow loss, no cooldown
	p.SetState(constants.StateShooting, false)
	p.SetState(constants.StateItem, "")
	p.clearEffects()
	p.shrinkNow()
	p.shakeAt = nil
	p.SetState(constants.StateDx, 0.0)
	p.SetState(constants.StateDy, 0.0)
	p.SetState(constants.StateLastLocUpdateTime, p.clock.Now())

	if p.respawns != nil && !p.respawns() {
		return
	}

	// Use configured respawn time (0 = instant respawn within this tick)
	respawnTime := p.respawnTimeSec
	if respawnTime <= 0 {
		p.doRespawn()
		return
	}

	p.setRespawnDeadline(respawnTime)
}

// setRespawnDeadline records a respawn deadline on the sim clock, respawnTime seconds from now; a
// later tick respawns the player.
func (p *PlayerGameObject) setRespawnDeadline(respawnTime float64) {
	p.respawnDeadline = p.clock.Now().Add(time.Duration(respawnTime * float64(time.Second)))
	p.respawnPending = true
}

// respawnIfDue respawns the player if a respawn is pending and the sim clock has
// reached its deadline. It reports whether the player respawned. The caller must hold
// eventMutex.
func (p *PlayerGameObject) respawnIfDue() bool {
	if !p.respawnPending || p.clock.Now().Before(p.respawnDeadline) {
		return false
	}
	p.respawnPending = false
	p.doRespawn()
	return true
}

// clearMovement forgets how the player moved before it was placed somewhere new: the keys
// it held, its dash, its wall jumps, the ground under it, its last stomp check, its fall out of the
// room, a giant's landing and the pull of black holes.
func (p *PlayerGameObject) clearMovement() {
	p.stompCheck = nil
	p.shakeAt = nil
	p.dropPull()
	p.held = heldKeys{}
	p.dashing = false
	p.kicking = false
	p.lastWall = noWall
	p.lastWrap = noWrapYet
	p.fellOutAt = time.Time{}
	p.thrown = false
	p.onGround = false
}

// clearEffects ends every player item that acts on the player, and the times after a shield and
// a hot potato.
//
// To change the effects, always store a new map, as here and in startEffect. Never change the
// stored one: those who read the state share it, so that would be a data race.
func (p *PlayerGameObject) clearEffects() {
	p.SetState(constants.StateEffects, map[string]float64{})
	p.shieldGraceEnd = time.Time{}
	p.magnetPulledAt = time.Time{}
	p.potato = nil
	p.potatoSafeUntil = time.Time{}
}

// doRespawn revives the player at a respawn location with full health and all its arrows.
func (p *PlayerGameObject) doRespawn() {
	respawnX, respawnY := p.getRespawnLocation()
	p.clearMovement()
	p.setStates(map[string]interface{}{
		constants.StateDead:              false,
		constants.StateHealth:            constants.PlayerStartingHealth,
		constants.StateArrowCount:        constants.PlayerStartingArrows,
		constants.StateX:                 respawnX,
		constants.StateY:                 respawnY,
		constants.StateDx:                0.0,
		constants.StateDy:                0.0,
		constants.StateDir:               math.Pi * 3 / 2,
		constants.StateJumpCount:         0,
		constants.StateDashCooldownUntil: float64(p.clock.Now().UnixMilli()),
		constants.StateLastLocUpdateTime: p.clock.Now(),
	})
}

// SetRespawnCondition makes the player respawn only from deaths at which respawns returns
// true. From any other it stays dead until Reset. Call it before the player gets events.
func (p *PlayerGameObject) SetRespawnCondition(respawns func() bool) {
	p.respawns = respawns
}

// SetRoomEffects makes the player, and the arrows it fires from now on, move under the
// effects of its room and lets it start them. Call it before the player gets events.
func (p *PlayerGameObject) SetRoomEffects(effects *RoomEffects) {
	p.roomEffects = effects
}

// StartDead makes a new player dead, with no respawn: it waits for Reset.
func (p *PlayerGameObject) StartDead() {
	p.SetState(constants.StateDead, true)
}

// StartRespawning makes a new player dead and respawns it after its respawn time, as if it had just
// died, but counts no death. Call it before the player gets events.
func (p *PlayerGameObject) StartRespawning() {
	p.SetState(constants.StateDead, true)
	p.setRespawnDeadline(p.respawnTimeSec)
}

// RespawnPending reports whether the player is dead and waiting for its respawn deadline.
func (p *PlayerGameObject) RespawnPending() bool {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	return p.respawnPending
}

// Reset resets the player to initial state at (x, y), the spawn location the room chose.
// This clears any pending respawn and resets all player state
func (p *PlayerGameObject) Reset(x, y float64) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	// Clear any pending respawn
	p.respawnPending = false
	p.respawnDeadline = time.Time{}

	p.clearMovement()
	p.inCountdown = false

	// Reset position to the spawn location
	p.SetState(constants.StateX, x)
	p.SetState(constants.StateY, y)

	// Reset velocity
	p.SetState(constants.StateDx, 0.0)
	p.SetState(constants.StateDy, 0.0)

	// Reset direction (pointing upward)
	p.SetState(constants.StateDir, math.Pi*3/2)

	// Reset health
	p.SetState(constants.StateHealth, constants.PlayerStartingHealth)

	// Reset dead state
	p.SetState(constants.StateDead, false)

	// Reset shooting state and end any shot cooldown
	p.SetState(constants.StateShooting, false)
	p.SetState(constants.StateShotCooldownUntil, float64(p.clock.Now().UnixMilli()))
	p.SetState(constants.StateDashCooldownUntil, float64(p.clock.Now().UnixMilli()))

	// End any catch window and catch cooldown
	p.clearCatch()

	// Reset jump count
	p.SetState(constants.StateJumpCount, 0)

	// Reset arrow count
	p.SetState(constants.StateArrowCount, constants.PlayerStartingArrows)

	// Lose any item, and the effects of those taken
	p.SetState(constants.StateItem, "")
	p.clearEffects()
	p.SetState(constants.StateRadius, constants.PlayerRadius)

	// Update last location update time
	p.SetState(constants.StateLastLocUpdateTime, p.clock.Now())
}

// GetProperty returns the game object's properties
func (p *PlayerGameObject) GetProperty(key GameObjectProperty) (interface{}, bool) {
	switch key {
	case GameObjectPropertyMassKg:
		return constants.PlayerMassKg, true
	default:
		return nil, false
	}
}

// GetEventTypes returns the event types this player is interested in
func (p *PlayerGameObject) GetEventTypes() []EventType {
	return []EventType{
		EventPlayerKeyInput,
		EventPlayerKeysReleased,
		EventPlayerClickInput,
		EventPlayerDirection,
		EventGameTick,
	}
}

func (p *PlayerGameObject) GetBoundingShape() geo.Shape {
	x, exists := p.GetStateValue(constants.StateX)
	if !exists {
		log.Printf("Player %s has no x state", p.GetID())
		return nil
	}
	y, exists := p.GetStateValue(constants.StateY)
	if !exists {
		log.Printf("Player %s has no y state", p.GetID())
		return nil
	}
	return geo.NewCircle(geo.NewPoint(x.(float64), y.(float64)), p.radius())
}

// radius returns the radius of the player's circle, for arrows, stomps, pickups and blocks alike.
func (p *PlayerGameObject) radius() float64 {
	radius, _ := p.GetStateValue(constants.StateRadius)
	return radius.(float64)
}
