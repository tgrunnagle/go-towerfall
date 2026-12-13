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
func GetExtrapolatedPosition(p GameObject, now time.Time) (float64, float64, float64, float64, error) {
	lastUpdateTime, exists := p.GetStateValue(constants.StateLastLocUpdateTime)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing lastLocUpdateTime state")
	}
	deltaTime := now.Sub(lastUpdateTime.(time.Time)).Seconds()

	dx, exists := p.GetStateValue(constants.StateDx)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing dx state")
	}
	dy, exists := p.GetStateValue(constants.StateDy)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing dy state")
	}

	_, exists = p.GetProperty(GameObjectPropertyMassKg)
	nextDy := dy.(float64)
	if exists {
		// Apply gravity
		nextDy += deltaTime * constants.AccelerationDueToGravityMetersPerSec2 * constants.PxPerMeter
	}

	// Cap velocity
	maxSpeed := constants.MaxVelocityMetersPerSec * constants.PxPerMeter
	if p.GetObjectType() == constants.ObjectTypeArrow {
		maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	}
	nextDy = capVelocity(nextDy, maxSpeed)
	nextDx := capVelocity(dx.(float64), maxSpeed)

	x, exists := p.GetStateValue(constants.StateX)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing x state")
	}
	y, exists := p.GetStateValue(constants.StateY)
	if !exists {
		return 0.0, 0.0, 0.0, 0.0, errors.New("missing y state")
	}

	nextX := x.(float64) + float64(dx.(float64))*deltaTime
	nextY := y.(float64) + float64(dy.(float64))*deltaTime
	return nextX, nextY, nextDx, nextDy, nil
}

// capVelocity limits a velocity on one axis to limit, in either direction.
// TODO cap velocity vector magnitude, rather than each direction
func capVelocity(velocity, limit float64) float64 {
	return math.Max(-limit, math.Min(velocity, limit))
}
