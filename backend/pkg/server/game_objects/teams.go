package game_objects

import "go-ws-server/pkg/server/constants"

// The teams of a match room with teams, or of a stepped room created with teams. A player of a
// room without teams has NoTeam.
const (
	NoTeam = 0
	Team1  = 1 // orange
	Team2  = 2 // blue
)

// Team returns the player's team, or NoTeam in a room without teams.
func (p *PlayerGameObject) Team() int {
	return int(p.team.Load())
}

// SetTeam puts the player in team. The team goes into the player's state, and so also into what
// the others get of it while it is cloaked.
func (p *PlayerGameObject) SetTeam(team int) {
	p.team.Store(int64(team))
	p.SetState(constants.StateTeam, team)
}

// CanHarm reports whether attacker can harm victim: it can, unless the two are teammates. A
// player can always harm itself, and a nil attacker, which is nobody, harms everybody. Arrows,
// stomps, blasts, mines and hot potatoes all ask it.
func CanHarm(attacker, victim *PlayerGameObject) bool {
	if attacker == nil || victim == nil || attacker == victim {
		return true
	}
	team := attacker.Team()
	return team == NoTeam || team != victim.Team()
}

// shooter returns the player that shot the arrow, or nil if it is not a player's.
func (a *ArrowGameObject) shooter() *PlayerGameObject {
	shooter, _ := a.SourcePlayer.(*PlayerGameObject)
	return shooter
}
