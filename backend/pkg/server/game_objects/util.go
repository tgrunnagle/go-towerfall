package game_objects

import (
	"errors"
	"go-ws-server/pkg/server/constants"
	"math"
	"time"
)

// GetExtrapolatedPosition returns the position and velocity of p at now, a reading of
// the room's sim clock, extrapolated from p's last location update. It is for arrows and
// bullets: a player moves under its own gravity and dashes, see PlayerGameObject.moveTo.
// effects, which may be nil, set the gravity: where it changes on the way, the move is split
// there, and each part goes by the velocity at its start.
func GetExtrapolatedPosition(p GameObject, now time.Time, effects *RoomEffects) (float64, float64, float64, float64, error) {
	lastUpdateTime, exists := p.GetStateValue(constants.StateLastLocUpdateTime)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing lastLocUpdateTime state")
	}

	dx, exists := p.GetStateValue(constants.StateDx)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing dx state")
	}
	dy, exists := p.GetStateValue(constants.StateDy)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing dy state")
	}
	x, exists := p.GetStateValue(constants.StateX)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing x state")
	}
	y, exists := p.GetStateValue(constants.StateY)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing y state")
	}

	gravity := 0.0
	if _, exists = p.GetProperty(GameObjectPropertyMassKg); exists {
		gravity = constants.AccelerationDueToGravityMetersPerSec2 * constants.PxPerMeter
	}
	maxSpeed := constants.MaxVelocityMetersPerSec * constants.PxPerMeter
	if p.GetObjectType() == constants.ObjectTypeArrow {
		maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	}

	nextX, nextY, nextDy := x.(float64), y.(float64), dy.(float64)
	for _, phase := range effects.gravityPhases(lastUpdateTime.(time.Time), now) {
		nextX += dx.(float64) * phase.seconds
		nextY += nextDy * phase.seconds
		nextDy = capVelocity(nextDy+phase.seconds*gravity*phase.ratio, maxSpeed)
	}
	nextDx := capVelocity(dx.(float64), maxSpeed)
	return nextX, nextY, nextDx, nextDy, nil
}

// capVelocity limits a velocity on one axis to limit, in either direction.
// TODO cap velocity vector magnitude, rather than each direction
func capVelocity(velocity, limit float64) float64 {
	return math.Max(-limit, math.Min(velocity, limit))
}
