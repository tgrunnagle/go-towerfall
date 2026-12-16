package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
)

const (
	// dashDuration is how long a dash lasts.
	dashDuration = time.Duration(constants.PlayerDashDurationSec*1000) * time.Millisecond
	// dashCooldownMs is the length of the dash cooldown from the start of the dash, in milliseconds.
	dashCooldownMs = int64(constants.PlayerDashCooldownSec * 1000)
	// dashVelocityEpsilon is the dash velocity in px/s below which an axis counts as
	// not moving: an aim straight up has a cosine a little off zero.
	dashVelocityEpsilon = 1e-6
)

// startDash turns m into a dash from now on, if the player has an air move left and no
// dash cooldown is active.
func (p *PlayerGameObject) startDash(m *playerMotion, now time.Time) {
	nowMs := now.UnixMilli()
	cooldownUntil, _ := p.GetStateValue(constants.StateDashCooldownUntil)
	if m.committed() || float64(nowMs) < cooldownUntil.(float64) {
		return
	}
	m.jumpCount++
	m.dashing = true
	m.kicking = false
	m.thrown = false
	m.dashEnd = now.Add(dashDuration)
	m.dx, m.dy = p.dashVelocity()
	p.SetState(constants.StateDashCooldownUntil, float64(nowMs+dashCooldownMs))
	p.actionCounts.Dashes++
}

// dashVelocity returns the velocity of a dash started now: towards the held keys, or
// along the aim when they give no direction.
func (p *PlayerGameObject) dashVelocity() (dx, dy float64) {
	const speed = constants.PlayerDashSpeedMetersPerSec * constants.PxPerMeter
	dirX, dirY := p.held.directionX(), p.held.directionY()
	if dirX == 0 && dirY == 0 {
		aim, _ := p.GetStateValue(constants.StateDir)
		dirY, dirX = math.Sincos(aim.(float64))
	}
	length := math.Hypot(dirX, dirY)
	dx, dy = dirX/length*speed, dirY/length*speed
	if math.Abs(dx) < dashVelocityEpsilon {
		dx = 0
	}
	if math.Abs(dy) < dashVelocityEpsilon {
		dy = 0
	}
	return dx, dy
}

// endDash applies the end rule: the player keeps half the dash velocity, none on an axis
// a surface stopped, and a player that can steer then follows its held keys.
func (m *playerMotion) endDash() {
	m.dashing = false
	m.dx /= 2
	m.dy /= 2
	if !m.committed() {
		m.dx = m.walkDx
	}
}
