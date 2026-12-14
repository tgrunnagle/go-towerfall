package game_objects

// ActionCounts counts what a player has done since its room was last reset. Dying and
// respawning do not clear it.
type ActionCounts struct {
	// StompKills is how many of the player's kills were landings on another player
	StompKills int `json:"stompKills"`
	// Catches is how many arrows the player caught
	Catches int `json:"catches"`
	// ArrowsShot is how many arrows the player fired. A cancelled or broken shot fires none
	ArrowsShot int `json:"arrowsShot"`
	// Dashes is how many dashes the player started
	Dashes int `json:"dashes"`
}

// ActionCounts returns the player's counts.
func (p *PlayerGameObject) ActionCounts() ActionCounts {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	return p.actionCounts
}

// countStompKill counts a stomp by the player that killed another one.
func (p *PlayerGameObject) countStompKill() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	p.actionCounts.StompKills++
}
