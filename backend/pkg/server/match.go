package server

import (
	"log"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

const (
	// MaxRoundsToWin is the most round wins a match can ask for.
	MaxRoundsToWin = 10

	matchMinPlayers = 2
	// comebackWinsBehind is how many wins fewer than the player with the most a player has at
	// least, to start a round with a comeback shield
	comebackWinsBehind = 2
	// roundCountdown is the time at the start of a round in which nobody can act. The client
	// shows it in three steps (COUNTDOWN_STEP_MS in frontend/public/Constants.js)
	roundCountdown = 1800 * time.Millisecond
	roundTimeLimit = 60 * time.Second
	// With sudden death the lava begins to rise this long into playing, and has covered the room
	// when its time runs out
	lavaDelay     = 40 * time.Second
	roundOverTime = 3 * time.Second // the client's replay of a winning kill fits in it
	matchOverTime = 6 * time.Second
)

// match is the state of the rounds played in a match room. The room's simulation lock
// guards it.
type match struct {
	roundsToWin int
	// suddenDeath makes lava rise in every round
	suddenDeath bool
	// lavaRose says that the lava has begun to rise in the current or last round
	lavaRose bool
	phase    types.MatchPhase
	// phaseStart is the sim time at which the phase began
	phaseStart time.Time
	// round is the number of the current or last round, from 1, and 0 while waiting
	round int
	// wins maps a player ID to the rounds that player has won in this match
	wins map[string]int
	// winnerID and winnerName name the player who won the round or match that is over.
	// They are empty in a draw and in the other phases.
	winnerID, winnerName string
	// awards are those of the match that is over, and nil in the other phases
	awards []types.MatchAward
	// unsent says that no update has carried the phase yet
	unsent bool
	// roundStarted says that the room has started a round, in this match or an earlier one
	roundStarted bool
}

// awardCounts gives the count of each kind of award from a player's stats, in the order an
// update lists the awards.
var awardCounts = []struct {
	kind  string
	count func(PlayerStats) int
}{
	{types.AwardCatches, func(s PlayerStats) int { return s.Catches }},
	{types.AwardStomps, func(s PlayerStats) int { return s.StompKills }},
	{types.AwardShots, func(s PlayerStats) int { return s.ArrowsShot }},
	{types.AwardDashes, func(s PlayerStats) int { return s.Dashes }},
	{types.AwardSelfKills, func(s PlayerStats) int { return s.SelfKills }},
}

// awardee is a player in the room as the awards see it.
type awardee struct {
	id, name string
	stats    PlayerStats
}

// awardsFor returns the awards for players: each kind goes to the one player with the highest
// count. With a tie for it, or a highest count of 0, nobody gets it.
func awardsFor(players []awardee) []types.MatchAward {
	var awards []types.MatchAward
	for _, award := range awardCounts {
		var best *awardee
		bestCount, tied := 0, false
		for i := range players {
			count := award.count(players[i].stats)
			switch {
			case count > bestCount:
				best, bestCount, tied = &players[i], count, false
			case count == bestCount:
				tied = true
			}
		}
		if best != nil && !tied {
			awards = append(awards, types.MatchAward{Kind: award.kind, PlayerID: best.id, Name: best.name, Count: bestCount})
		}
	}
	return awards
}

func newMatch(roundsToWin int, suddenDeath bool) *match {
	return &match{roundsToWin: roundsToWin, suddenDeath: suddenDeath, phase: types.MatchPhaseWaiting, wins: make(map[string]int)}
}

// enter starts a phase, with nobody as the winner.
func (m *match) enter(phase types.MatchPhase, now time.Time) {
	m.phase = phase
	m.phaseStart = now
	m.winnerID, m.winnerName = "", ""
	m.awards = nil
	m.unsent = true
	if phase != types.MatchPhaseRoundOver && phase != types.MatchPhaseMatchOver {
		m.lavaRose = false
	}
}

// waiting reports whether the match waits for a second player.
func (m *match) waiting() bool {
	return m.phase == types.MatchPhaseWaiting
}

// IsMatchRoom reports whether the room plays rounds.
func (r *GameRoom) IsMatchRoom() bool {
	return r.match != nil
}

// lavaInfo returns when and where the lava of the current round rises, or nil if none does: in a
// room without sudden death and in any phase but playing. The caller must hold simLock.
func (r *GameRoom) lavaInfo() *types.LavaInfo {
	m := r.match
	if m == nil || !m.suddenDeath || m.phase != types.MatchPhasePlaying {
		return nil
	}
	_, canvasSizeY := r.currentMap().GetCanvasSize()
	return &types.LavaInfo{
		StartMs: m.phaseStart.Add(lavaDelay).UnixMilli(),
		EndMs:   m.phaseStart.Add(roundTimeLimit).UnixMilli(),
		FromY:   float64(canvasSizeY) + constants.RoomWrapDistancePx,
		ToY:     -constants.RoomWrapDistancePx,
	}
}

// resolveLava lets the lava, once it has begun to rise, kill the players it has reached. The room
// calls it in each game tick, holding simLock.
func (r *GameRoom) resolveLava(roomObjects []game_objects.GameObject) ([]*game_objects.PlayerGameObject, []*game_objects.GameEvent) {
	lava := r.lavaInfo()
	if lava == nil {
		return nil, nil
	}
	roseAt := r.match.phaseStart.Add(lavaDelay)
	elapsed := r.clock.Now().Sub(roseAt)
	if elapsed < 0 {
		return nil, nil
	}
	r.match.lavaRose = true
	risen := min(1, elapsed.Seconds()/(roundTimeLimit-lavaDelay).Seconds())
	surfaceY := lava.FromY + risen*(lava.ToY-lava.FromY)
	return game_objects.ResolveLava(r.ID, roomObjects, surfaceY, roseAt)
}

// advanceMatch moves a match room on to its next phase if the current one has ended. It
// follows every game tick, after all deaths of that tick. The caller must hold simLock.
func (r *GameRoom) advanceMatch() {
	m := r.match
	if m == nil {
		return
	}
	now := r.clock.Now()
	elapsed := now.Sub(m.phaseStart)
	players := r.playerObjects()

	switch m.phase {
	case types.MatchPhaseWaiting:
		if len(players) >= matchMinPlayers {
			r.startMatch(now)
		}
	case types.MatchPhaseCountdown:
		if elapsed >= roundCountdown {
			m.enter(types.MatchPhasePlaying, now)
			r.endCountdown()
		}
	case types.MatchPhasePlaying:
		var living []*game_objects.PlayerGameObject
		for _, player := range players {
			if _, _, alive := player.Location(); alive {
				living = append(living, player)
			}
		}
		if len(living) == 1 {
			r.winRound(living[0], now)
		} else if len(living) == 0 || elapsed >= roundTimeLimit {
			m.enter(types.MatchPhaseRoundOver, now)
		}
	case types.MatchPhaseRoundOver:
		if elapsed >= roundOverTime {
			r.startRound(now)
		}
	case types.MatchPhaseMatchOver:
		if elapsed < matchOverTime {
			return
		}
		if len(players) >= matchMinPlayers {
			r.startMatch(now)
		} else {
			r.waitForPlayers(now)
		}
	}
}

// startMatch starts round 1 of a new match. The caller must hold simLock.
func (r *GameRoom) startMatch(now time.Time) {
	r.match.round = 0
	clear(r.match.wins)
	r.LockObject.Lock()
	r.clearPlayerStats()
	r.LockObject.Unlock()
	r.startRound(now)
}

// startRound starts the countdown of the next round of the match, with the players in place.
// With map rotation every round but the room's first is on another map, which is in place
// before the players are placed. The caller must hold simLock.
func (r *GameRoom) startRound(now time.Time) {
	if r.match.roundStarted {
		r.changeMap()
	}
	r.match.roundStarted = true
	r.match.round++
	r.match.enter(types.MatchPhaseCountdown, now)
	r.restartPlayers()
	r.giveComebackShields()
	for _, player := range r.playerObjects() {
		player.StartCountdown()
	}
	if r.itemDrops != nil {
		r.restartItemDrops(now.Add(roundCountdown))
	}
}

// giveComebackShields gives a shield to every player that has at least comebackWinsBehind wins
// fewer than the player with the most, in a room with item drops: who turned items off wants
// none. Nobody gets one with comeback_shields off. It follows restartPlayers, which takes away any
// shield of the last round. The caller must hold simLock.
func (r *GameRoom) giveComebackShields() {
	if r.itemDrops == nil || r.featureOff(FeatureComebackShields) {
		return
	}
	players := r.playerObjects()
	most := 0
	for _, player := range players {
		most = max(most, r.match.wins[player.GetID()])
	}
	for _, player := range players {
		if r.match.wins[player.GetID()] <= most-comebackWinsBehind {
			player.GiveShield()
		}
	}
}

// endCountdown lets the players act. The caller must hold simLock.
func (r *GameRoom) endCountdown() {
	for _, player := range r.playerObjects() {
		player.EndCountdown()
	}
}

// waitForPlayers ends the match for good, with the player that is left, if any, alive.
// The caller must hold simLock.
func (r *GameRoom) waitForPlayers(now time.Time) {
	r.match.round = 0
	clear(r.match.wins)
	r.match.enter(types.MatchPhaseWaiting, now)
	r.restartPlayers()
}

// winRound gives the round to winner, and the match too if that was the last win it
// needed. The caller must hold simLock.
func (r *GameRoom) winRound(winner *game_objects.PlayerGameObject, now time.Time) {
	m := r.match
	m.wins[winner.GetID()]++
	if m.wins[winner.GetID()] >= m.roundsToWin {
		r.winMatch(winner, now)
		return
	}
	m.enter(types.MatchPhaseRoundOver, now)
	m.winnerID, m.winnerName = winner.GetID(), winner.Name
}

// winMatch ends the match with winner as its winner, and gives the awards of the match. The
// caller must hold simLock, and not LockObject.
func (r *GameRoom) winMatch(winner *game_objects.PlayerGameObject, now time.Time) {
	m := r.match
	m.enter(types.MatchPhaseMatchOver, now)
	m.winnerID, m.winnerName = winner.GetID(), winner.Name
	m.awards = r.matchAwards()
	r.siem.matchWon(r, winner.GetID(), m.round)
	log.Printf("Player %s won the match in room %s after %d rounds", winner.GetID(), r.ID, m.round)
}

// matchAwards returns the awards for the players in the room, from their stats of now, and none
// with awards off. The caller must hold simLock, and not LockObject.
func (r *GameRoom) matchAwards() []types.MatchAward {
	if r.featureOff(FeatureAwards) {
		return nil
	}
	var players []awardee
	for _, player := range r.playerObjects() {
		if stats, ok := r.GetPlayerStats(player.GetID()); ok {
			players = append(players, awardee{id: player.GetID(), name: player.Name, stats: *stats})
		}
	}
	return awardsFor(players)
}

// playerLeftMatch gives the match to the last player left, dead or alive, when a leave
// ends it. That happens before anyone can join: leaving must not save a player from
// losing. The caller must hold simLock.
func (r *GameRoom) playerLeftMatch(playerID string) {
	m := r.match
	if m == nil {
		return
	}
	delete(m.wins, playerID)
	if m.phase != types.MatchPhaseCountdown && m.phase != types.MatchPhasePlaying && m.phase != types.MatchPhaseRoundOver {
		return
	}
	if players := r.playerObjects(); len(players) == 1 {
		r.winMatch(players[0], r.clock.Now())
		// If the leave came in a countdown, the player that is left can act now
		r.endCountdown()
	}
}

// matchPhaseUnsent reports whether the match entered a phase that no update has carried
// yet. The caller must hold simLock.
func (r *GameRoom) matchPhaseUnsent() bool {
	return r.match != nil && r.match.unsent
}

// matchInfo returns the match state that goes into an update, or nil for a room in free
// play. The caller must hold simLock.
func (r *GameRoom) matchInfo() *types.MatchStateInfo {
	m := r.match
	if m == nil {
		return nil
	}
	info := &types.MatchStateInfo{
		Phase:       m.phase,
		Round:       m.round,
		RoundsToWin: m.roundsToWin,
		WinnerID:    m.winnerID,
		WinnerName:  m.winnerName,
		Scores:      []types.MatchScore{},
		Awards:      m.awards,
		Lava:        r.lavaInfo(),
		ItemVote:    r.itemVoteInfo(),
	}
	if m.phase == types.MatchPhaseCountdown {
		info.CountdownEndMs = m.phaseStart.Add(roundCountdown).UnixMilli()
	}
	for _, player := range r.playerObjects() {
		info.Scores = append(info.Scores, types.MatchScore{PlayerID: player.GetID(), Name: player.Name, Wins: m.wins[player.GetID()]})
	}
	return info
}

// playerObjects returns the room's players in the order they joined. Spectators have no
// object.
func (r *GameRoom) playerObjects() []*game_objects.PlayerGameObject {
	var players []*game_objects.PlayerGameObject
	for _, id := range r.ObjectManager.GetPlayerIDs() {
		obj, _ := r.ObjectManager.GetObject(id)
		if player, ok := obj.(*game_objects.PlayerGameObject); ok {
			players = append(players, player)
		}
	}
	return players
}
