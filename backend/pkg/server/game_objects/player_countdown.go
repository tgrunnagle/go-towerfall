package game_objects

import (
	"strings"

	"go-ws-server/pkg/server/constants"
)

// StartCountdown keeps the player from acting until EndCountdown or Reset: it can only aim.
// Call it right after Reset, while the player stands still and holds no key.
func (p *PlayerGameObject) StartCountdown() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	p.inCountdown = true
}

// EndCountdown lets a player that waits for the end of a countdown act. One that holds A or D
// walks.
func (p *PlayerGameObject) EndCountdown() {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()
	if !p.inCountdown {
		return
	}
	p.inCountdown = false
	if _, _, alive := p.Location(); alive {
		p.SetState(constants.StateDx, p.walkVelocity())
	}
}

// dropInCountdown reports whether event has no effect on a player during a countdown: a click, or
// a key. It remembers which of A and D are held, for the end of the countdown. The caller must hold
// eventMutex.
func (p *PlayerGameObject) dropInCountdown(event *GameEvent) bool {
	switch event.EventType {
	case EventPlayerClickInput:
		return true
	case EventPlayerKeyInput:
		if playerID, _ := event.Data["playerId"].(string); playerID != p.GetID() {
			return true
		}
		key, _ := event.Data["key"].(string)
		key = strings.ToUpper(key)
		isDown, ok := event.Data["isDown"].(bool)
		if ok && (key == "A" || key == "D") {
			p.held.set(key, isDown)
		}
		return true
	default:
		return false
	}
}
