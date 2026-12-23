package game_objects

// ActionCounts counts what a player has done since its room last cleared the stats. Dying,
// respawning and Reset do not clear it.
type ActionCounts struct {
	// StompKills is how many of the player's kills were landings on another player
	StompKills int `json:"stompKills"`
	// Catches is how many arrows the player caught
	Catches int `json:"catches"`
	// ArrowsShot is how many arrows the player fired. A cancelled or broken shot fires none
	ArrowsShot int `json:"arrowsShot"`
	// Dashes is how many dashes the player started
	Dashes int `json:"dashes"`
	// ArrowPickups is how many loose arrows, or arrows a magnet dropped, the player took into
	// its quiver. A catch is none
	ArrowPickups int `json:"arrowPickups"`
	// ItemPickups is how many items other than hot potatoes the player took from the room
	ItemPickups int `json:"itemPickups"`
}

// ActionCounts returns the player's counts.
func (p *PlayerGameObject) ActionCounts() ActionCounts {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	return p.actionCounts
}

// ClearActionCounts sets the player's counts to 0.
func (p *PlayerGameObject) ClearActionCounts() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	p.actionCounts = ActionCounts{}
}

// countStompKill counts a stomp by the player that killed another one.
func (p *PlayerGameObject) countStompKill() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	p.actionCounts.StompKills++
}
