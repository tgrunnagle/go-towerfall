package game_objects

import (
	"sync"
	"time"

	"go-ws-server/pkg/server/constants"
)

// lowGravityDuration is how long the low gravity lasts from when its item is taken.
const lowGravityDuration = time.Duration(constants.LowGravityDurationSec * float64(time.Second))

// RoomEffects is what the room items that have been taken do to everyone in a room: for now
// the low gravity. A room holds one and shares it with its players and their arrows. A nil
// RoomEffects has no effects, so that objects made without a room keep the normal gravity.
type RoomEffects struct {
	mutex sync.Mutex
	// lowGravityStart and lowGravityEnd are the sim times between which the gravity is low.
	// They are equal when it has never been, or after a Clear. Only the last such time is
	// kept: every object moves on each tick, so none still has an earlier one to cross.
	lowGravityStart, lowGravityEnd time.Time
}

// gravityPhase is a part of a move during which the same gravity acts.
type gravityPhase struct {
	seconds float64
	// ratio is the part of the normal gravity that acts
	ratio float64
}

// NewRoomEffects returns the effects of a room where no room item has been taken.
func NewRoomEffects() *RoomEffects {
	return &RoomEffects{}
}

// Clear ends every effect, as a reset or a new round does.
func (e *RoomEffects) Clear() {
	if e == nil {
		return
	}
	e.mutex.Lock()
	defer e.mutex.Unlock()
	e.lowGravityStart, e.lowGravityEnd = time.Time{}, time.Time{}
}

// Active returns the effects that act at now, each kind with the sim time in milliseconds at
// which it ends, or nil if none does.
func (e *RoomEffects) Active(now time.Time) map[string]float64 {
	if e == nil {
		return nil
	}
	e.mutex.Lock()
	defer e.mutex.Unlock()
	if !e.lowGravityAt(now) {
		return nil
	}
	return map[string]float64{constants.ItemKindLowGravity: float64(e.lowGravityEnd.UnixMilli())}
}

// startLowGravity makes the gravity low from now for lowGravityDuration. If it is low
// already, it stays low for that long from now.
func (e *RoomEffects) startLowGravity(now time.Time) {
	if e == nil {
		return
	}
	e.mutex.Lock()
	defer e.mutex.Unlock()
	if !e.lowGravityAt(now) {
		e.lowGravityStart = now
	}
	e.lowGravityEnd = now.Add(lowGravityDuration)
}

// lowGravityAt reports whether the gravity is low at t. The caller must hold mutex.
func (e *RoomEffects) lowGravityAt(t time.Time) bool {
	return !t.Before(e.lowGravityStart) && t.Before(e.lowGravityEnd)
}

// gravityPhases cuts a move from one time to another where the gravity changes, at the start
// or the end of the low gravity, and returns the parts in order. A move with no change, or
// one that takes no time, is one part.
func (e *RoomEffects) gravityPhases(from, to time.Time) []gravityPhase {
	if e == nil {
		return []gravityPhase{{seconds: to.Sub(from).Seconds(), ratio: 1}}
	}
	e.mutex.Lock()
	defer e.mutex.Unlock()

	ratio := func(t time.Time) float64 {
		if e.lowGravityAt(t) {
			return constants.LowGravityRatio
		}
		return 1
	}
	var phases []gravityPhase
	start := from
	for _, change := range []time.Time{e.lowGravityStart, e.lowGravityEnd} {
		if change.After(start) && change.Before(to) {
			phases = append(phases, gravityPhase{seconds: change.Sub(start).Seconds(), ratio: ratio(start)})
			start = change
		}
	}
	return append(phases, gravityPhase{seconds: to.Sub(start).Seconds(), ratio: ratio(start)})
}

// gravitySeconds returns how long the normal gravity would have to act to change a velocity
// as much as the gravity from one time to another does.
func (e *RoomEffects) gravitySeconds(from, to time.Time) float64 {
	total := 0.0
	for _, phase := range e.gravityPhases(from, to) {
		total += phase.seconds * phase.ratio
	}
	return total
}
