package game_objects

import (
	"maps"
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
)

const (
	// cloakDuration is how long a cloak lasts.
	cloakDuration = time.Duration(constants.CloakDurationSec * float64(time.Second))
	// cloakShimmerInterval is the time from one shimmer of a cloaked player to the next.
	cloakShimmerInterval = time.Duration(constants.CloakShimmerIntervalSec * float64(time.Second))
)

// shimmer is what the other players know of where a cloaked player is.
type shimmer struct {
	x, y float64
	// radius is how big the player was there
	radius float64
	// at is when the player was there
	at time.Time
}

// startCloak makes the other players get only the player's shimmers for cloakDuration from now
// on. The first one is due at once: the tick that calls it ends with shimmerIfDue.
func (p *PlayerGameObject) startCloak(now time.Time) {
	p.startTimedEffect(constants.ItemKindCloak, cloakDuration, now)
	p.lastShimmer = shimmer{}
}

// endCloak ends the player's cloak, if it has one.
func (p *PlayerGameObject) endCloak() {
	if _, exists := p.effects()[constants.ItemKindCloak]; exists {
		p.endEffect(constants.ItemKindCloak)
	}
}

// cloaked reports whether the player is hidden from the other players at a time.
func (p *PlayerGameObject) cloaked(at time.Time) bool {
	active, _ := p.timedEffect(constants.ItemKindCloak, at)
	return active
}

// shimmerIfDue shows the other players where a cloaked player is now, if its last shimmer is
// cloakShimmerInterval ago or it has had none. It reports whether it did.
func (p *PlayerGameObject) shimmerIfDue(now time.Time) bool {
	last := p.lastShimmer.at
	if !p.cloaked(now) || (!last.IsZero() && now.Sub(last) < cloakShimmerInterval) {
		return false
	}
	x, y, _ := p.Location()
	p.lastShimmer = shimmer{x: x, y: y, radius: p.radius(), at: now}
	return true
}

// CloakedState returns what the other players get in place of GetState while the player is
// cloaked, and false while it is not. It has every key of GetState. What would tell where the
// player is, how big it has become there, how it moves, or that it draws, dashes, catches or aims has the value that it has
// for a player at rest, at the place of its last shimmer.
func (p *PlayerGameObject) CloakedState() (state map[string]interface{}, cloaked bool) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	now := p.clock.Now()
	if !p.cloaked(now) {
		return nil, false
	}
	state = p.BaseGameObject.GetState()
	maps.Copy(state, map[string]interface{}{
		constants.StateCloaked:            true,
		constants.StateX:                  p.lastShimmer.x,
		constants.StateY:                  p.lastShimmer.y,
		constants.StateRadius:             p.lastShimmer.radius,
		constants.StateLastLocUpdateTime:  p.lastShimmer.at,
		constants.StateDx:                 0.0,
		constants.StateDy:                 0.0,
		constants.StateDir:                math.Pi * 3 / 2,
		constants.StateJumpCount:          0,
		constants.StateShooting:           false,
		constants.StateShootingStartTime:  0.0,
		constants.StateShotCooldownUntil:  0.0,
		constants.StateDashing:            false,
		constants.StateDashCooldownUntil:  0.0,
		constants.StateCatching:           false,
		constants.StateCatchCooldownUntil: 0.0,
		constants.StateEffects:            p.effectsAt(now),
	})
	return state, true
}

// PlayerPosition says that the values of XKey and YKey in the data of an event are where a
// player was. Both are empty for an event about a player whose data has no position of it.
type PlayerPosition struct {
	PlayerID   string
	XKey, YKey string
}

// PlayerPositions returns which positions in the event's data are those of players, as far as
// the data has them. A cloaked player is hidden in them too.
func (e *GameEvent) PlayerPositions() []PlayerPosition {
	switch source := e.SourceObject.(type) {
	case *PlayerGameObject:
		if e.EventType == EventJumpPadUsed {
			// Its x and y are those of the pad
			return []PlayerPosition{{PlayerID: source.GetID()}}
		}
		return []PlayerPosition{{PlayerID: source.GetID(), XKey: "x", YKey: "y"}}
	case *ArrowGameObject:
		if source.SourcePlayer == nil {
			return nil
		}
		shooterID := source.SourcePlayer.GetID()
		switch e.EventType {
		case EventBlink:
			return []PlayerPosition{{PlayerID: shooterID, XKey: "x1", YKey: "y1"}, {PlayerID: shooterID, XKey: "x2", YKey: "y2"}}
		case EventSwap:
			positions := []PlayerPosition{{PlayerID: shooterID, XKey: "x1", YKey: "y1"}}
			if target := source.swapTarget.Load(); target != nil {
				positions = append(positions, PlayerPosition{PlayerID: target.GetID(), XKey: "x2", YKey: "y2"})
			}
			return positions
		}
	}
	return nil
}
