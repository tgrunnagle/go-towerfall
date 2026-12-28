package server

import (
	"log"

	"go-ws-server/pkg/server/game_objects"
)

// setSpectator makes a person of the room a spectator or a player, and reports whether that
// changed its role. The person keeps its place, its connection and the role of game master.
//
// To spectator, its player object goes by the rules of a leave. To player, it gets a new object by
// the rules of a join, but in free play it is dead and respawns after the usual time, so that
// nobody skips a respawn by switching twice.
//
// It does nothing for somebody who is not in the room any more, a bot player, or in a training or
// stepped room. The check and the switch are one hold of simLock, so nobody who has left meanwhile
// gets an object, which nobody could remove.
func (r *GameRoom) setSpectator(playerID string, isSpectator bool) bool {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	if r.IsTrainingMode() || r.IsStepped() {
		return false
	}
	player, inRoom := r.GetPlayer(playerID)
	if !inRoom || player.IsBot || player.IsSpectator == isSpectator {
		return false
	}

	if isSpectator {
		// Before the role changes, as it takes LockObject for the awards of a match that ends
		r.removePlayerObject(playerID)
	}
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	player.IsSpectator = isSpectator
	if isSpectator {
		delete(r.PlayerStats, playerID)
		log.Printf("Player %s spectates in room %s", playerID, r.ID)
		return true
	}

	r.PlayerStats[playerID] = &PlayerStats{}
	object := r.newPlayerObject(player, game_objects.NoTeam)
	if r.match == nil {
		object.StartRespawning()
	}
	r.addObject(object)
	log.Printf("Spectator %s plays in room %s", playerID, r.ID)
	return true
}
