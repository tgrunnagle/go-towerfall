package game_objects

import (
	"errors"
	"go-ws-server/pkg/server/constants"
	"math"
	"time"
)

// GetExtrapolatedPosition returns the position and velocity of p at now, a reading of
// the room's sim clock, extrapolated from p's last location update.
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
		gravity := constants.AccelerationDueToGravityMetersPerSec2
		if p.GetObjectType() == constants.ObjectTypePlayer {
			gravity = constants.PlayerGravityMetersPerSec2
		}
		nextDy += deltaTime * gravity * constants.PxPerMeter
	}

	// Cap velocity
	// TODO cap velocity vector magnitude, rather than each direction
	maxSpeed := constants.MaxVelocityMetersPerSec * constants.PxPerMeter
	if p.GetObjectType() == constants.ObjectTypeArrow {
		maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter
	}
	nextDy = math.Max(-maxSpeed, math.Min(nextDy, maxSpeed))
	nextDx := math.Max(-maxSpeed, math.Min(dx.(float64), maxSpeed))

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
