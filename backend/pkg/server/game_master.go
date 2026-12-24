package server

import (
	"math/rand"
	"slices"
	"time"
)

// GameMasterTimeout is how long a game master may be without a connection before the role
// passes to a candidate.
const GameMasterTimeout = 30 * time.Second

// GameMasterCheckInterval is how often the server looks for game masters that have been without
// a connection for GameMasterTimeout.
const GameMasterCheckInterval = time.Second

// withWallClock makes the room read the wall-clock time from now, for the connections of its
// players. Tests set it to a clock of their own.
func withWallClock(now func() time.Time) RoomOption {
	return func(c *roomConfig) {
		c.now = now
	}
}

// GameMasterID returns the ID of the room's game master, or "" if it has none.
func (r *GameRoom) GameMasterID() string {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	return r.gameMasterID
}

// gameMaster returns the ID of the room's game master and the name it joined with, read in one
// hold, or two empty strings if the room has none.
func (r *GameRoom) gameMaster() (id, name string) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	if master, inRoom := r.Players[r.gameMasterID]; inRoom {
		return master.ID, master.Name
	}
	return "", ""
}

// gameMasterByToken returns the player or spectator of this room that a token belongs to, or
// nil if there is none, and whether it is the game master.
func (r *GameRoom) gameMasterByToken(token string) (*ConnectedPlayer, bool) {
	player := r.playerByToken(token)
	if player == nil {
		return nil, false
	}
	return player, player.ID == r.GameMasterID()
}

// setGameMaster makes a player the game master. It is for the creator of the room.
func (r *GameRoom) setGameMaster(playerID string) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	r.gameMasterID = playerID
}

// setConnectedPlayers records which players of the room have an open connection, and passes the
// role of game master on if that calls for it. It reports whether the game master changed.
func (r *GameRoom) setConnectedPlayers(connected map[string]bool) bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	now := r.now()
	for id, player := range r.Players {
		if player.connected && !connected[id] {
			player.lostConnectionAt = now
		}
		player.connected = connected[id]
	}
	return r.updateGameMasterLocked(now)
}

// updateGameMaster passes the role of game master on if that is due, as when the game master has
// been without a connection for GameMasterTimeout. It reports whether the game master changed.
func (r *GameRoom) updateGameMaster() bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	return r.updateGameMasterLocked(r.now())
}

// updateGameMasterLocked is updateGameMaster for a caller that holds LockObject. Choosing the
// game master and setting it happen in one hold, so a room never has two. The rules (see "Game
// master" in docs/architecture/backend/match-settings.md): the role passes to a random candidate
// when the game master has left the room or been without a connection for GameMasterTimeout.
// Without a candidate, a game master that is still in the room keeps the role, and otherwise the
// room has none.
func (r *GameRoom) updateGameMasterLocked(now time.Time) bool {
	master, inRoom := r.Players[r.gameMasterID]
	if inRoom && (master.connected || now.Sub(master.lostConnectionAt) < GameMasterTimeout) {
		return false
	}
	candidates := r.gameMasterCandidatesLocked()
	if len(candidates) == 0 {
		if inRoom || r.gameMasterID == "" {
			return false
		}
		r.gameMasterID = ""
		return true
	}
	// Sorted, so that only the draw decides
	slices.Sort(candidates)
	next := candidates[rand.Intn(len(candidates))] //nolint:gosec // G404: choosing a game master is no security decision
	changed := next != r.gameMasterID
	r.gameMasterID = next
	return changed
}

// gameMasterCandidatesLocked returns the IDs of those the role of game master can pass to: the
// players with an open connection that are no bot players, and only if there are none, the
// spectators with one. In a training or stepped room a spectator is never a candidate: its client
// may drive it over HTTP without a connection, and must not lose the role to somebody who watches.
// The caller must hold LockObject.
func (r *GameRoom) gameMasterCandidatesLocked() []string {
	var players, spectators []string
	for id, player := range r.Players {
		switch {
		case !player.connected || player.IsBot:
		case player.IsSpectator:
			spectators = append(spectators, id)
		default:
			players = append(players, id)
		}
	}
	if len(players) > 0 || r.IsTrainingMode() || r.IsStepped() {
		return players
	}
	return spectators
}
