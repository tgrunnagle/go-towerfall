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
	// respawnDeadline is the sim time at or after which a dead player respawns,
	// on the first game tick that sees it. respawnPending says whether it is set.
	// Wall-clock rooms handle ticks on overlapping goroutines, so both are guarded
	// by respawnMutex to keep two ticks from both respawning the player.
	respawnDeadline    time.Time
	respawnPending     bool
	respawnMutex       sync.Mutex
	getRespawnLocation func() (float64, float64)
	wrapPosition       func(float64, float64) (float64, float64)
	respawnTimeSec     float64
	clock              Clock
	// onGround says that the player's stored location is at rest on a solid, so it
	// is not falling between ticks. State reads are concurrent with ticks.
	onGround atomic.Bool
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
	player.SetState(constants.StateDir, math.Pi*3/2) // Point downward
	player.SetState(constants.StateLastLocUpdateTime, clock.Now())
	player.SetState(constants.StateRadius, constants.PlayerRadius)         // Player radius
	player.SetState(constants.StateHealth, constants.PlayerStartingHealth) // Player health
	player.SetState(constants.StateDead, false)                            // Player is not dead
	player.SetState(constants.StateShooting, false)                        // Player is not shooting
	player.SetState(constants.StateJumpCount, 0)
	player.SetState(constants.StateArrowCount, constants.PlayerStartingArrows) // Starting arrows
	// A cooldown that ends now: no shot cooldown is active
	player.SetState(constants.StateShotCooldownUntil, float64(clock.Now().UnixMilli()))

	return player
}

// Handle processes events for the player
func (p *PlayerGameObject) Handle(event *GameEvent, roomObjects []GameObject) *GameObjectHandleEventResult {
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

	stateChanged := false
	var raisedEvents []*GameEvent = nil
	switch event.EventType {
	case EventPlayerKeyInput:
		stateChanged, raisedEvents = p.handlePlayerKeyInput(event, roomObjects)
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
	result := p.BaseGameObject.GetState() // Extrapolate position without updating state
	nextX, nextY, nextDx, nextDy, err := GetExtrapolatedPosition(p, p.clock.Now())
	if err != nil {
		log.Printf("Failed to extrapolate player position: %v", err)
		return result
	}
	result[constants.StateX] = nextX
	result[constants.StateY] = nextY
	result[constants.StateDx] = nextDx
	result[constants.StateDy] = nextDy
	if p.onGround.Load() {
		// The ground holds the player up. Clients keep extrapolating from this state
		// until the next update, so a trace of gravity would draw it in the floor.
		result[constants.StateDy] = 0.0
	}
	return result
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
	motion, err := p.moveTo(now, roomObjects)
	if err != nil {
		log.Printf("Failed to move player: %v", err)
		return false, nil
	}
	// The next tick starts from this position and may not see this landing
	if motion.onGround {
		p.SetState(constants.StateJumpCount, 0)
	}

	p.wrap(motion)

	// Update velocity based on key event
	key = strings.ToUpper(key)
	if isDown {
		switch key {
		case "W": // Jump
			// Only allow jumping if we haven't exceeded max jumps
			jumpCount, exists := p.GetStateValue(constants.StateJumpCount)
			if !exists || jumpCount.(int) < constants.PlayerMaxJumps {
				motion.dy = -1.0 * constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
				if exists {
					p.SetState(constants.StateJumpCount, jumpCount.(int)+1)
				} else {
					p.SetState(constants.StateJumpCount, 1)
				}
			}
		case "S": // Dive
			// Only allow diving if we haven't exceeded max jumps
			jumpCount, exists := p.GetStateValue(constants.StateJumpCount)
			if !exists || jumpCount.(int) < constants.PlayerMaxJumps {
				motion.dy = 1.0 * constants.PlayerJumpSpeedMetersPerSec * constants.PxPerMeter
				if exists {
					p.SetState(constants.StateJumpCount, jumpCount.(int)+1)
				} else {
					p.SetState(constants.StateJumpCount, 1)
				}
			}
		case "A": // Left
			motion.dx = -1.0 * constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
		case "D": // Right
			motion.dx = 1.0 * constants.PlayerSpeedXMetersPerSec * constants.PxPerMeter
		}
	} else {
		// On key release, stop movement in that direction if we were moving that way
		switch key {
		case "A":
			if motion.dx < 0 {
				motion.dx = 0
			}
		case "D":
			if motion.dx > 0 {
				motion.dx = 0
			}
		}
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

		// Start shooting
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

			// create an arrow
			startTimeMs, _ := p.GetStateValue(constants.StateShootingStartTime)
			elapsedSec := float64(p.clock.Now().UnixMilli()-int64(startTimeMs.(float64))) / 1000.0
			powerRatio := math.Min(elapsedSec/constants.ArrowMaxPowerTimeSec, 1.0)
			xClick := event.Data["x"].(float64)
			yClick := event.Data["y"].(float64)
			arrow := NewArrowGameObject(uuid.New().String(), p, xClick, yClick, powerRatio, p.wrapPosition, p.clock)
			return true, []*GameEvent{NewGameEvent(
				"",
				EventObjectCreated,
				map[string]interface{}{
					"type":   constants.ObjectTypeArrow,
					"object": arrow,
				},
				1,
				p,
			)}
		}
		return false, nil
	}

	// right click
	if event.Data["button"].(int) == 2 {
		// if right click, stop shooting
		if shooting, exists := p.GetStateValue(constants.StateShooting); exists && shooting.(bool) {
			p.SetState(constants.StateShooting, false)
			return true, nil
		}
		return false, nil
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
	motion, err := p.moveTo(now, roomObjects)
	if err != nil {
		log.Printf("Failed to move player: %v", err)
		return false, nil
	}
	raisedEvents := p.collisionEvents(event.RoomID, motion)
	playerShape := p.getBoundingShapeFor(motion.x, motion.y)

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
		if obj.GetID() == p.GetID() {
			continue
		}

		if isSolid, exists := obj.GetProperty(GameObjectPropertyIsSolid); exists && isSolid.(bool) {
			continue
		}

		otherShape := obj.GetBoundingShape()
		if otherShape == nil {
			continue
		}

		collides, collisionPoints := otherShape.CollidesWith(playerShape)
		passed, passedPoints := p.passedBy(obj, playerShape)
		if passed {
			collisionPoints = passedPoints
		}
		if !collides && !passed {
			continue
		}

		// Handle collisions with arrows
		objType := obj.GetObjectType()
		switch objType {
		case constants.ObjectTypeArrow:
			// A landed arrow is picked up, unless it flew through the player on its way
			if grounded, exists := obj.GetStateValue(constants.StateArrowGrounded); exists && grounded.(bool) && !passed {
				// Pick up arrow if we have room
				if arrowCount, exists := p.GetStateValue(constants.StateArrowCount); exists && arrowCount.(int) < constants.PlayerMaxArrows {
					p.SetState(constants.StateArrowCount, arrowCount.(int)+1)
					// Mark arrow as destroyed
					obj.SetState(constants.StateDestroyedAtX, collisionPoints[0].X)
					obj.SetState(constants.StateDestroyedAtY, collisionPoints[0].Y)
					obj.SetState(constants.StateDestroyed, true)
					stateChanged = true
				}
			} else {
				// Check if the arrow was shot by another player
				if obj.(*ArrowGameObject).SourcePlayer != p {
					// Handle regular arrow collision (damage)
					p.handleDeath()
					died = true

					// Create a grounded arrow if the player has any
					if arrowCount, exists := p.GetStateValue(constants.StateArrowCount); exists && arrowCount.(int) > 0 {
						arrow := newDroppedArrowGameObject(uuid.New().String(), p, p.wrapPosition, p.clock)
						raisedEvents = append(raisedEvents, NewGameEvent(
							event.RoomID,
							EventObjectCreated,
							map[string]interface{}{
								"type":   constants.ObjectTypeArrow,
								"object": arrow,
							},
							1,
							p,
						))
					}

					// Mark arrow as destroyed
					obj.SetState(constants.StateDestroyedAtX, collisionPoints[0].X)
					obj.SetState(constants.StateDestroyedAtY, collisionPoints[0].Y)
					obj.SetState(constants.StateDestroyed, true)

					// Get the killer's player ID from the arrow source
					killerID := ""
					if arrow, ok := obj.(*ArrowGameObject); ok && arrow.SourcePlayer != nil {
						killerID = arrow.SourcePlayer.GetID()
					}

					raisedEvents = append(raisedEvents, NewGameEvent(
						event.RoomID,
						EventPlayerDied,
						map[string]interface{}{
							"objectID": p.GetID(),
							"killerID": killerID,
							"x":        playerShape.GetCenter().X,
							"y":        playerShape.GetCenter().Y,
						},
						10,
						p,
					))
					stateChanged = true
				}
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
		p.SetState(constants.StateJumpCount, 0)
	}

	// Update location state
	if !died {
		p.wrap(motion)
		p.storeMotion(motion, now)
	}

	if p.breakOverchargedShot(now) {
		stateChanged = true
	}

	return stateChanged, raisedEvents
}

// overchargeBreakMs is how long after the press a held shot breaks: full charge
// plus the over-charge allowance, in milliseconds.
const overchargeBreakMs = int64((constants.ArrowMaxPowerTimeSec + constants.ArrowOverchargeBreakSec) * 1000)

// breakCooldownMs is the length of the shot cooldown after a break, in milliseconds.
const breakCooldownMs = int64(constants.ArrowBreakCooldownSec * 1000)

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

// passedBy reports whether obj is another player's arrow that flew through shape,
// the player's, on a long move in its last tick, and where. The arrow may have
// landed since.
func (p *PlayerGameObject) passedBy(obj GameObject, shape geo.Shape) (bool, []*geo.Point) {
	arrow, ok := obj.(*ArrowGameObject)
	if !ok || arrow.SourcePlayer == p {
		return false, nil
	}
	return arrow.passedThrough(shape)
}

func (p *PlayerGameObject) handleDeath() {
	p.SetState(constants.StateDead, true)
	// A shot held through death is gone: no arrow, no arrow loss, no cooldown
	p.SetState(constants.StateShooting, false)
	p.SetState(constants.StateDx, 0.0)
	p.SetState(constants.StateDy, 0.0)
	p.SetState(constants.StateLastLocUpdateTime, p.clock.Now())

	// Use configured respawn time (0 = instant respawn within this tick)
	respawnTime := p.respawnTimeSec
	if respawnTime <= 0 {
		p.doRespawn()
		return
	}

	// Record a respawn deadline on the sim clock; a later tick respawns the player
	p.respawnMutex.Lock()
	p.respawnDeadline = p.clock.Now().Add(time.Duration(respawnTime * float64(time.Second)))
	p.respawnPending = true
	p.respawnMutex.Unlock()
}

// respawnIfDue respawns the player if a respawn is pending and the sim clock has
// reached its deadline. It reports whether the player respawned. The check and the
// respawn happen under respawnMutex, so concurrent ticks respawn the player once.
func (p *PlayerGameObject) respawnIfDue() bool {
	p.respawnMutex.Lock()
	defer p.respawnMutex.Unlock()

	if !p.respawnPending || p.clock.Now().Before(p.respawnDeadline) {
		return false
	}
	p.respawnPending = false
	p.doRespawn()
	return true
}

// doRespawn revives the player at a respawn location with full health.
func (p *PlayerGameObject) doRespawn() {
	p.SetState(constants.StateDead, false)
	p.SetState(constants.StateHealth, constants.PlayerStartingHealth)
	respawnX, respawnY := p.getRespawnLocation()
	p.SetState(constants.StateX, respawnX)
	p.SetState(constants.StateY, respawnY)
	p.SetState(constants.StateDx, 0.0)
	p.SetState(constants.StateDy, 0.0)
	p.onGround.Store(false)
	p.SetState(constants.StateDir, math.Pi*3/2)
	p.SetState(constants.StateLastLocUpdateTime, p.clock.Now())
}

// CancelRespawnTimer clears any pending respawn deadline
func (p *PlayerGameObject) CancelRespawnTimer() {
	p.respawnMutex.Lock()
	defer p.respawnMutex.Unlock()
	p.respawnPending = false
	p.respawnDeadline = time.Time{}
}

// RespawnPending reports whether the player is dead and waiting for its respawn deadline.
func (p *PlayerGameObject) RespawnPending() bool {
	p.respawnMutex.Lock()
	defer p.respawnMutex.Unlock()
	return p.respawnPending
}

// Reset resets the player to initial state at (x, y), the spawn location the room chose.
// This clears any pending respawn and resets all player state
func (p *PlayerGameObject) Reset(x, y float64) {
	// Clear any pending respawn
	p.CancelRespawnTimer()

	// Reset position to the spawn location
	p.SetState(constants.StateX, x)
	p.SetState(constants.StateY, y)

	// Reset velocity
	p.SetState(constants.StateDx, 0.0)
	p.SetState(constants.StateDy, 0.0)
	p.onGround.Store(false)

	// Reset direction (pointing downward)
	p.SetState(constants.StateDir, math.Pi*3/2)

	// Reset health
	p.SetState(constants.StateHealth, constants.PlayerStartingHealth)

	// Reset dead state
	p.SetState(constants.StateDead, false)

	// Reset shooting state and end any shot cooldown
	p.SetState(constants.StateShooting, false)
	p.SetState(constants.StateShotCooldownUntil, float64(p.clock.Now().UnixMilli()))

	// Reset jump count
	p.SetState(constants.StateJumpCount, 0)

	// Reset arrow count
	p.SetState(constants.StateArrowCount, constants.PlayerStartingArrows)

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
	return p.getBoundingShapeFor(x.(float64), y.(float64))
}

func (p *PlayerGameObject) getBoundingShapeFor(x float64, y float64) geo.Shape {
	point := geo.NewPoint(x, y)
	return geo.NewCircle(point, constants.PlayerRadius)
}
