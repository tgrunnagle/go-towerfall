package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// crumbleGoDelay is how long after a living player first rests on a crumbling platform it goes.
	crumbleGoDelay = time.Duration(constants.CrumbleGoSec * float64(time.Second))
	// crumbleBackDelay is how long after it goes a crumbling platform comes back, if its place is
	// free by then.
	crumbleBackDelay = time.Duration(constants.CrumbleBackSec * float64(time.Second))
	// arrowPointSlopPx is how far past its point an arrow that landed from a flight of its own may
	// touch a crumbling platform and still lie on it: the shape that stopped it pointed along its
	// way in that tick, which can differ a little from its velocity at the end.
	arrowPointSlopPx = 2.0
	// arrowRestReachPx is how far from a crumbling platform the place of an arrow that lies on it
	// can be, for an arrow that did not land from a flight of its own, whose point is not known. An
	// arrow that a dying player drops lies at the player's centre, a radius above the ground.
	arrowRestReachPx = max(constants.ArrowLengthPx, constants.PlayerRadius)
)

// CrumbleGameObject is a crumbling platform: an unbroken run of cells of a map in one row. It is
// solid like a block until a living player has rested on it, and CrumbleGoSec later it is gone:
// players and arrows pass through it, and the arrows that lay on it are gone too. CrumbleBackSec
// after that it comes back, as soon as no living player is in its place. Its state has the corner
// points pts, like a block, gone, and goesMs, the sim time at which it goes, or 0 while nobody has
// set it off. A change goes out with the update of the tick that made it.
type CrumbleGameObject struct {
	*BaseGameObject
	shape *geo.Polygon
	// goesAt is when the platform goes, and zero while nobody has set it off. backAt is when it
	// comes back at the earliest, and zero while it is there. Only ResolveCrumbles and Restore use
	// them, with the room's simulation lock held
	goesAt, backAt time.Time
}

// NewCrumbleGameObject returns a crumbling platform with the corner points of a rectangle, top left
// first and clockwise, in place and not set off.
func NewCrumbleGameObject(id string, points []*geo.Point) *CrumbleGameObject {
	crumble := &CrumbleGameObject{
		BaseGameObject: NewBaseGameObject(id, constants.ObjectTypeCrumble),
		shape:          geo.NewPolygon(points),
	}
	crumble.setStates(map[string]interface{}{
		constants.StateID:     id,
		constants.StatePoints: points,
		constants.StateGone:   false,
		constants.StateGoesMs: int64(0),
	})
	return crumble
}

// GetBoundingShape returns the platform's rectangle, also while it is gone.
func (c *CrumbleGameObject) GetBoundingShape() geo.Shape {
	return c.shape
}

// GetProperty returns the game object's properties: it is solid unless it is gone.
func (c *CrumbleGameObject) GetProperty(key GameObjectProperty) (interface{}, bool) {
	switch key {
	case GameObjectPropertyIsSolid:
		return !c.Gone(), true
	default:
		return nil, false
	}
}

// Gone reports whether the platform has gone and is not solid.
func (c *CrumbleGameObject) Gone() bool {
	gone, _ := c.GetStateValue(constants.StateGone)
	return gone.(bool)
}

// Restore puts the platform back, not set off, as at the start of a round. It reports whether that
// changed it.
func (c *CrumbleGameObject) Restore() bool {
	changed := c.Gone() || !c.goesAt.IsZero()
	c.goesAt, c.backAt = time.Time{}, time.Time{}
	c.setStates(map[string]interface{}{
		constants.StateGone:   false,
		constants.StateGoesMs: int64(0),
	})
	return changed
}

// ResolveCrumbles moves each crumbling platform among roomObjects on to now, a reading of the
// room's sim clock. One that a living player rests on is set off, and goes crumbleGoDelay later,
// whoever stands on it then. Every arrow that lies on it goes with it, mines, black holes and
// recall arrows too, with an object_destroyed event each, and none of them explodes or flies on.
// crumbleBackDelay after it went it comes back, once no living player overlaps its place. It
// returns the platforms it changed and the events that raises. The room calls it once every
// object has handled a tick and before anything else, so that the rest of the tick sees the ground
// as it is now. Without setOff, as with crumbling platforms off in the room, no platform is set
// off, and one that is gone or set off already still goes and comes back.
func ResolveCrumbles(roomID string, roomObjects []GameObject, now time.Time, setOff bool) ([]GameObject, []*GameEvent) {
	var crumbles []*CrumbleGameObject
	var players []*PlayerGameObject
	for _, obj := range roomObjects {
		switch o := obj.(type) {
		case *CrumbleGameObject:
			crumbles = append(crumbles, o)
		case *PlayerGameObject:
			players = append(players, o)
		}
	}
	var changed []GameObject
	var events []*GameEvent
	for _, crumble := range crumbles {
		if crumble.Gone() {
			if crumble.comeBack(now, players) {
				changed = append(changed, crumble)
			}
			continue
		}
		if setOff && crumble.goesAt.IsZero() && crumble.carriesAny(players) {
			crumble.goesAt = now.Add(crumbleGoDelay)
			crumble.SetState(constants.StateGoesMs, crumble.goesAt.UnixMilli())
			changed = append(changed, crumble)
		}
		if !crumble.goesAt.IsZero() && !now.Before(crumble.goesAt) {
			crumble.backAt = crumble.goesAt.Add(crumbleBackDelay)
			crumble.SetState(constants.StateGone, true)
			changed = append(changed, crumble)
			events = append(events, crumble.takeArrows(roomID, roomObjects)...)
		}
	}
	return changed, events
}

// carriesAny reports whether one of players is alive and at rest on the platform's top.
func (c *CrumbleGameObject) carriesAny(players []*PlayerGameObject) bool {
	for _, player := range players {
		x, y, standing := player.standsAt()
		if !standing {
			continue
		}
		// From above: a touch of its side, as at a wall jump, or from below does not count
		if contact := findContact(x, y, player.radius(), c.shape); contact != nil && contact.axisY < 0 {
			return true
		}
	}
	return false
}

// comeBack makes a gone platform solid again if its time is up and no living player overlaps its
// place, and reports whether it did.
func (c *CrumbleGameObject) comeBack(now time.Time, players []*PlayerGameObject) bool {
	if now.Before(c.backAt) {
		return false
	}
	solids := []*geo.Polygon{c.shape}
	for _, player := range players {
		if x, y, alive := player.Location(); alive && overlapsAny(x, y, player.radius(), solids) {
			return false
		}
	}
	return c.Restore()
}

// takeArrows destroys every arrow among roomObjects that lies on the platform, and returns an
// object_destroyed event for each.
func (c *CrumbleGameObject) takeArrows(roomID string, roomObjects []GameObject) []*GameEvent {
	var events []*GameEvent
	for _, obj := range roomObjects {
		arrow, ok := obj.(*ArrowGameObject)
		if !ok || !c.carriesArrow(arrow) {
			continue
		}
		at := arrow.position()
		arrow.setStates(map[string]interface{}{
			constants.StateDestroyed:    true,
			constants.StateDestroyedAtX: at.X,
			constants.StateDestroyedAtY: at.Y,
		})
		events = append(events, NewGameEvent(roomID, EventObjectDestroyed, map[string]interface{}{
			"objectID": arrow.GetID(),
			"x":        at.X,
			"y":        at.Y,
		}, 10, arrow))
	}
	return events
}

// carriesArrow reports whether an arrow lies on the platform: it has landed, nobody has used it,
// and the arrow, from its place, the tail, to its point, touches the platform. For an arrow that
// did not land from a flight of its own, whose point is not known, its place is within
// arrowRestReachPx of the platform instead.
func (c *CrumbleGameObject) carriesArrow(arrow *ArrowGameObject) bool {
	if destroyed, _ := arrow.GetStateValue(constants.StateDestroyed); destroyed == true {
		return false
	}
	if grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded); grounded != true {
		return false
	}
	at := arrow.position()
	if dir := arrow.landDir; dir != nil {
		reach := constants.ArrowLengthPx + arrowPointSlopPx
		touches, _ := geo.NewLine(at, geo.NewPoint(at.X+dir.X*reach, at.Y+dir.Y*reach)).CollidesWith(c.shape)
		return touches
	}
	if c.shape.Contains(at) {
		return true
	}
	nearest := c.shape.NearestBoundaryPoint(at)
	return math.Hypot(at.X-nearest.X, at.Y-nearest.Y) <= arrowRestReachPx
}
