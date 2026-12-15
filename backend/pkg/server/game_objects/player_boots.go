package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
)

// featherBootsDuration is how long feather boots last.
const featherBootsDuration = time.Duration(constants.FeatherBootsDurationSec * float64(time.Second))

// featherBoots reports whether the player wears feather boots at a time, and when they end.
func (p *PlayerGameObject) featherBoots(at time.Time) (worn bool, end time.Time) {
	return p.timedEffect(constants.ItemKindFeatherBoots, at)
}

// wearBoots tells the motion whether the player now wears feather boots, and until when. The
// air move they add ends the commitment of a player that used 2: dx then follows the held
// keys. During a dash the end rule does that instead.
func (m *playerMotion) wearBoots(worn bool, end time.Time) {
	couldSteer := m.steerable()
	m.boots, m.bootsEnd = worn, end
	if !couldSteer && m.steerable() {
		m.dx = m.walkDx
	}
}

// expireBoots takes feather boots off that have ended by now. A player that has used 2 air
// moves or more is then committed, with the dx it has.
func (m *playerMotion) expireBoots(now time.Time) {
	if m.boots && !now.Before(m.bootsEnd) {
		m.boots = false
	}
}

// airMoves returns how many air moves the player can make before it must land.
func (m *playerMotion) airMoves() int {
	if m.boots {
		return constants.FeatherBootsAirMoves
	}
	return constants.PlayerMaxJumps
}

// pulledDown returns the player's dy after gravity added speed to it. Feather boots take a
// part away from what it adds while the player moves down, but not while it moves up, so that
// a jump stays as high.
func (m *playerMotion) pulledDown(speed float64) float64 {
	dy := m.dy + speed
	if !m.boots || dy <= 0 {
		return dy
	}
	// The speed at which the player started to move down, or 0 if that was on the way
	start := math.Max(0, m.dy)
	return start + (dy-start)*constants.FeatherBootsFallGravityRatio
}
