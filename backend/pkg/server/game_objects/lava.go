package game_objects

import "time"

// deathCauseLava is the cause that a player_died event carries for a death in the lava.
const deathCauseLava = "lava"

// ResolveLava kills the living players that the lava of a room has reached, unless a shield saves
// them: each whose centre is below its surface, at surfaceY, and each that has wrapped across the
// lower edge of the room at or after roseAt, when the lava began to rise. That wrap happens inside
// the player's own move, which can end at the top of the room. It returns the players it changed
// and the events that raises. The room calls it after ResolveHotPotatoes, so that a player who
// dies otherwise in the tick does not die in the lava, and before ResolveShakes.
func ResolveLava(roomID string, roomObjects []GameObject, surfaceY float64, roseAt time.Time) ([]*PlayerGameObject, []*GameEvent) {
	var changed []*PlayerGameObject
	var events []*GameEvent
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok || !player.takeLavaTouch(surfaceY, roseAt) {
			continue
		}
		if _, deathEvents := player.dieAndDropArrow(roomID, "", deathCauseLava); len(deathEvents) > 0 {
			changed = append(changed, player)
			events = append(events, deathEvents...)
		}
	}
	return changed, events
}

// takeLavaTouch reports whether the lava reaches the player (see ResolveLava). It forgets the
// player's wrap across the lower edge, so that each counts once: one that a shield saved from is
// above the lava again.
func (p *PlayerGameObject) takeLavaTouch(surfaceY float64, roseAt time.Time) bool {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	fellOut := !p.fellOutAt.IsZero() && !p.fellOutAt.Before(roseAt)
	p.fellOutAt = time.Time{}
	_, y, alive := p.Location()
	return alive && (fellOut || y > surfaceY)
}
