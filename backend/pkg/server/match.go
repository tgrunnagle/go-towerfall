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
	// MaxLavaDelaySec is the longest a stepped room with sudden death can ask its lava to wait
	// after a reset.
	MaxLavaDelaySec = 60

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
	lavaDelay = 40 * time.Second
	// lavaRiseTime is how long the lava takes from the lower wrap line of the room to the upper one
	lavaRiseTime  = roundTimeLimit - lavaDelay
	roundOverTime = 3 * time.Second // the client's replay of a winning kill fits in it
	matchOverTime = 6 * time.Second
)

// match is the state of the rounds played in a match room. The room's simulation lock
// guards it.
type match struct {
	// roundsToWin and suddenDeath follow the room's settings in effect, which change at once
	// outside the rounds and at the next round during them
	roundsToWin int
	// suddenDeath makes lava rise in every round
	suddenDeath bool
	// teams makes two teams play, where the side that wins a round is a team, not a player. It
	// follows the settings in effect too, and a change of it starts a new match (see changeTeams)
	teams bool
	// lavaRose says that the lava has begun to rise in the current or last round
	lavaRose bool
	phase    types.MatchPhase
	// phaseStart is the sim time at which the phase began
	phaseStart time.Time
	// round is the number of the current or last round, from 1, and 0 while waiting
	round int
	// wins maps a player ID to the rounds that player has won in this match. With teams it is
	// empty, and teamWins maps a team to the rounds it has won instead
	wins     map[string]int
	teamWins map[int]int
	// winnerID and winnerName name the player who won the round or match that is over, and
	// winnerTeam the team, in a room with teams. They are empty in a draw and in the other phases,
	// and in paused once the game master has changed the teams (see changeTeams).
	winnerID, winnerName string
	winnerTeam           int
	// awards are those of the match that is over, and nil in the other phases and in paused once the
	// game master has changed the teams
	awards []types.MatchAward
	// unsent says that no update has carried the phase yet
	unsent bool
	// roundStarted says that the room has started a round, in this match or an earlier one
	roundStarted bool
	// pausedBy is the game master that paused the match, while paused
	pausedBy string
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

func newMatch(roundsToWin int, suddenDeath, teams bool) *match {
	return &match{
		roundsToWin: roundsToWin,
		suddenDeath: suddenDeath,
		teams:       teams,
		phase:       types.MatchPhaseWaiting,
		wins:        make(map[string]int),
		teamWins:    make(map[int]int),
	}
}

// enter starts a phase, with nobody as the winner.
func (m *match) enter(phase types.MatchPhase, now time.Time) {
	m.phase = phase
	m.phaseStart = now
	m.winnerID, m.winnerName = "", ""
	m.winnerTeam = game_objects.NoTeam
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

// clearWins sets the wins of every player and team to 0.
func (m *match) clearWins() {
	clear(m.wins)
	clear(m.teamWins)
}

// winsOf returns the rounds that player has won in this match: with teams, those of its team.
func (m *match) winsOf(player *game_objects.PlayerGameObject) int {
	if m.teams {
		return m.teamWins[player.Team()]
	}
	return m.wins[player.GetID()]
}

// IsMatchRoom reports whether the room plays rounds now. The game master may switch the room
// between free play and a match, so a caller that acts on the answer must check it again under
// simLock, in the same hold as what it does.
func (r *GameRoom) IsMatchRoom() bool {
	return r.matchRoom.Load()
}

// lavaRoseAt returns the sim time at which the lava of the current round, or of the current
// episode of a stepped room, begins to rise, and false if none rises: in a room without sudden
// death, in a match room in any phase but playing, and in a room in free play that is not stepped.
// In a stepped room it rises the room's lava delay after its last reset. The caller must hold
// simLock.
func (r *GameRoom) lavaRoseAt() (time.Time, bool) {
	if m := r.match; m != nil {
		if !m.suddenDeath || m.phase != types.MatchPhasePlaying {
			return time.Time{}, false
		}
		return m.phaseStart.Add(lavaDelay), true
	}
	if !r.IsStepped() || r.settings == nil || !r.settings.SuddenDeath {
		return time.Time{}, false
	}
	return r.episodeStart.Add(r.steppedLavaDelay), true
}

// lavaInfo returns when and where the lava of the current round or episode rises, or nil if none
// does (see lavaRoseAt). The caller must hold simLock.
func (r *GameRoom) lavaInfo() *types.LavaInfo {
	roseAt, rises := r.lavaRoseAt()
	if !rises {
		return nil
	}
	_, canvasSizeY := r.currentMap().GetCanvasSize()
	return &types.LavaInfo{
		StartMs: roseAt.UnixMilli(),
		EndMs:   roseAt.Add(lavaRiseTime).UnixMilli(),
		FromY:   float64(canvasSizeY) + constants.RoomWrapDistancePx,
		ToY:     -constants.RoomWrapDistancePx,
	}
}

// lavaHasRisen reports whether the lava has begun to rise in the current or last round, or in the
// current episode of a stepped room, so that no new item drops. The caller must hold simLock.
func (r *GameRoom) lavaHasRisen() bool {
	if r.match != nil {
		return r.match.lavaRose
	}
	roseAt, rises := r.lavaRoseAt()
	return rises && !r.clock.Now().Before(roseAt)
}

// resolveLava lets the lava, once it has begun to rise, kill the players it has reached. In a
// stepped room its surface stays at the top once it got there. The room calls it in each game
// tick, holding simLock.
func (r *GameRoom) resolveLava(roomObjects []game_objects.GameObject) ([]*game_objects.PlayerGameObject, []*game_objects.GameEvent) {
	lava := r.lavaInfo()
	if lava == nil {
		return nil, nil
	}
	roseAt, _ := r.lavaRoseAt()
	elapsed := r.clock.Now().Sub(roseAt)
	if elapsed < 0 {
		return nil, nil
	}
	if r.match != nil {
		r.match.lavaRose = true
	}
	risen := min(1, elapsed.Seconds()/lavaRiseTime.Seconds())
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
		livingTeams := make(map[int]bool)
		for _, player := range players {
			if _, _, alive := player.Location(); alive {
				living = append(living, player)
				livingTeams[player.Team()] = true
			}
		}
		switch {
		case m.teams && len(livingTeams) == 1:
			r.winTeamRound(living[0].Team(), now)
		case !m.teams && len(living) == 1:
			r.winRound(living[0], now)
		case len(living) == 0 || elapsed >= roundTimeLimit:
			m.enter(types.MatchPhaseRoundOver, now)
		}
	case types.MatchPhaseRoundOver:
		if elapsed >= roundOverTime {
			teamsChanged := r.applyPendingSettings()
			switch {
			case r.match == nil:
				// A switch to free play ends the match here
			case teamsChanged:
				// Player wins and team wins do not convert, so a change of teams starts a new match
				r.startNextMatch(now)
			default:
				r.applyQueuedTeams()
				r.startRound(now)
			}
		}
	case types.MatchPhaseMatchOver:
		if elapsed >= matchOverTime {
			r.endMatchOver(now)
		}
	case types.MatchPhasePaused:
		if r.pauseHolderGone() {
			r.endMatchOver(now)
		}
	}
}

// endMatchOver does what the end of match_over does: it puts the settings that wait in effect, and
// starts a new match, or waits for a second player, unless they switch the room to free play. The
// caller must hold simLock.
func (r *GameRoom) endMatchOver(now time.Time) {
	r.applyPendingSettings()
	if r.match == nil {
		return
	}
	r.startNextMatch(now)
}

// startNextMatch starts round 1 of a new match, or waits for a second player when the room has
// fewer than two, with the queued changes of team done. The caller must hold simLock.
func (r *GameRoom) startNextMatch(now time.Time) {
	r.applyQueuedTeams()
	if len(r.playerObjects()) >= matchMinPlayers {
		r.startMatch(now)
	} else {
		r.waitForPlayers(now)
	}
}

// startMatch starts round 1 of a new match, with both teams filled. The caller must hold simLock.
func (r *GameRoom) startMatch(now time.Time) {
	r.match.round = 0
	r.match.clearWins()
	if r.match.teams {
		r.fillEmptyTeam()
	}
	r.LockObject.Lock()
	r.clearPlayerStats()
	r.LockObject.Unlock()
	r.startRound(now)
}

// startRound starts the countdown of the next round of the match, with the players in place.
// The round is on the map the game master chose for it, if any, and else, with map rotation,
// every round but the room's first is on another map. The map is in place before the players are
// placed. The caller must hold simLock.
func (r *GameRoom) startRound(now time.Time) {
	if next := r.nextRoundMap; next != nil {
		r.nextRoundMap = nil
		r.setMap(next)
	} else if r.match.roundStarted {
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
	if r.itemDropsOn() {
		r.restartItemDrops(now.Add(roundCountdown))
	}
}

// giveComebackShields gives a shield to every player that has at least comebackWinsBehind wins
// fewer than the player with the most, or with teams to every player of a team that far behind
// the other, in a room with item drops: who turned items off wants none. Nobody gets one with
// comeback_shields off. It follows restartPlayers, which takes away any shield of the last round.
// The caller must hold simLock.
func (r *GameRoom) giveComebackShields() {
	if !r.itemDropsOn() || r.featureOff(FeatureComebackShields) {
		return
	}
	players := r.playerObjects()
	most := 0
	for _, player := range players {
		most = max(most, r.match.winsOf(player))
	}
	for _, player := range players {
		if r.match.winsOf(player) <= most-comebackWinsBehind {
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

// waitForPlayers ends the match for good, with the player that is left, if any, alive, on the map
// the game master chose for the next round, if any, which the next round keeps. The caller must
// hold simLock.
func (r *GameRoom) waitForPlayers(now time.Time) {
	r.match.round = 0
	r.match.clearWins()
	r.match.enter(types.MatchPhaseWaiting, now)
	if r.nextRoundMap != nil {
		r.setMap(r.nextRoundMap)
	}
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
	r.siem.matchWon(r, winner.GetID(), game_objects.NoTeam, m.round)
	log.Printf("Player %s won the match in room %s after %d rounds", winner.GetID(), r.ID, m.round)
}

// winTeamRound gives the round to team, and the match too if that was the last win it needed.
// The caller must hold simLock.
func (r *GameRoom) winTeamRound(team int, now time.Time) {
	m := r.match
	m.teamWins[team]++
	if m.teamWins[team] >= m.roundsToWin {
		r.winTeamMatch(team, now)
		return
	}
	m.enter(types.MatchPhaseRoundOver, now)
	m.winnerTeam = team
}

// winTeamMatch ends the match with team as its winner, and gives the awards of the match, which
// go to players. The SIEM hears of the member of the team that joined first. The caller must hold
// simLock, and not LockObject.
func (r *GameRoom) winTeamMatch(team int, now time.Time) {
	m := r.match
	m.enter(types.MatchPhaseMatchOver, now)
	m.winnerTeam = team
	m.awards = r.matchAwards()
	firstID := ""
	if members := r.teamMembers(team); len(members) > 0 {
		firstID = members[0].GetID()
	}
	r.siem.matchWon(r, firstID, team, m.round)
	log.Printf("Team %d won the match in room %s after %d rounds", team, r.ID, m.round)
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
// ends it, or with teams to the other team when a leave empties a team. That happens before
// anyone can join: leaving must not save a player from losing. The caller must hold simLock.
func (r *GameRoom) playerLeftMatch(playerID string) {
	m := r.match
	if m == nil {
		return
	}
	delete(m.wins, playerID)
	if m.phase != types.MatchPhaseCountdown && m.phase != types.MatchPhasePlaying && m.phase != types.MatchPhaseRoundOver {
		return
	}
	if m.teams {
		team, won := r.teamLeftAlone()
		if !won {
			return
		}
		r.winTeamMatch(team, r.clock.Now())
	} else {
		players := r.playerObjects()
		if len(players) != 1 {
			return
		}
		r.winMatch(players[0], r.clock.Now())
	}
	// If the leave came in a countdown, the players that are left can act now
	r.endCountdown()
}

// teamLeftAlone returns the team that still has players when the other has none, and whether
// there is one. The caller must hold simLock.
func (r *GameRoom) teamLeftAlone() (int, bool) {
	team1, team2 := len(r.teamMembers(game_objects.Team1)), len(r.teamMembers(game_objects.Team2))
	switch {
	case team1 == 0 && team2 > 0:
		return game_objects.Team2, true
	case team2 == 0 && team1 > 0:
		return game_objects.Team1, true
	default:
		return game_objects.NoTeam, false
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
		WinnerTeam:  m.winnerTeam,
		Scores:      []types.MatchScore{},
		Awards:      m.awards,
		Lava:        r.lavaInfo(),
		ItemVote:    r.itemVoteInfo(),
	}
	if m.phase == types.MatchPhaseCountdown {
		info.CountdownEndMs = m.phaseStart.Add(roundCountdown).UnixMilli()
	}
	for _, player := range r.playerObjects() {
		info.Scores = append(info.Scores, types.MatchScore{PlayerID: player.GetID(), Name: player.Name, Team: player.Team(), NextTeam: player.QueuedTeam(), Wins: m.winsOf(player)})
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

// teamMembers returns the players of team in the order they joined. The caller must hold simLock.
func (r *GameRoom) teamMembers(team int) []*game_objects.PlayerGameObject {
	var members []*game_objects.PlayerGameObject
	for _, player := range r.playerObjects() {
		if player.Team() == team {
			members = append(members, player)
		}
	}
	return members
}

// nextRoundTeamSize returns how many players team has in the next round, with the queued changes of
// team done. The caller must hold simLock.
func (r *GameRoom) nextRoundTeamSize(team int) int {
	size := 0
	for _, player := range r.playerObjects() {
		if player.NextRoundTeam() == team {
			size++
		}
	}
	return size
}

// smallerTeam returns the team with fewer players in the next round, which is the first that one
// who joins during a round plays, or Team1 if both have as many: the team of a player who joins
// without naming one. The caller must hold simLock.
func (r *GameRoom) smallerTeam() int {
	if r.nextRoundTeamSize(game_objects.Team2) < r.nextRoundTeamSize(game_objects.Team1) {
		return game_objects.Team2
	}
	return game_objects.Team1
}

// splitTeams puts the room's players on the two teams at random, with the room's random source, so
// that the sizes of the teams differ by at most one: in a shuffled order the players go to team 1
// and team 2 in turn, and team 1 has the one more of an odd count. A spectator has no team. The
// caller must hold simLock.
func (r *GameRoom) splitTeams() {
	players := r.playerObjects()
	r.spawnRand.Shuffle(len(players), func(i, j int) { players[i], players[j] = players[j], players[i] })
	for i, player := range players {
		player.SetTeam(game_objects.Team1 + i%2)
	}
}

// clearTeams takes every player of the room off its team. The caller must hold simLock.
func (r *GameRoom) clearTeams() {
	for _, player := range r.playerObjects() {
		if player.Team() != game_objects.NoTeam {
			player.SetTeam(game_objects.NoTeam)
		}
	}
}

// fillEmptyTeam moves the player that joined last over to the other team when that team has
// nobody, so that a match always has both teams. Otherwise the teams stay as the players chose
// them, also when one is bigger. Only the start of a match calls it. The caller must hold simLock.
func (r *GameRoom) fillEmptyTeam() {
	team1, team2 := r.teamMembers(game_objects.Team1), r.teamMembers(game_objects.Team2)
	switch {
	case len(team2) == 0 && len(team1) >= 2:
		team1[len(team1)-1].SetTeam(game_objects.Team2)
	case len(team1) == 0 && len(team2) >= 2:
		team2[len(team2)-1].SetTeam(game_objects.Team1)
	}
}

// applyQueuedTeams puts every player with a queued team on it, before a round starts. If players
// have left the room since they queued, the switches may empty a team. Then, of those who switched
// off it, the one that joined last stays on it. The caller must hold simLock.
func (r *GameRoom) applyQueuedTeams() {
	var switched []*game_objects.PlayerGameObject
	for _, player := range r.playerObjects() {
		if team := player.QueuedTeam(); team != game_objects.NoTeam {
			player.SetTeam(team)
			switched = append(switched, player)
		}
	}
	if len(switched) == 0 {
		return
	}
	// With a team empty, everybody who switched came from it
	if _, alone := r.teamLeftAlone(); alone {
		last := switched[len(switched)-1]
		last.SetTeam(otherTeam(last.Team()))
	}
}

// teamTargetError is the error of a move of a player that cannot have a team: one that is not in
// the room or a spectator. Its text is the error the client gets.
type teamTargetError string

func (e teamTargetError) Error() string { return string(e) }

const (
	// errPlayerNotInRoom is the error of a move of a player that is not in the room
	errPlayerNotInRoom teamTargetError = "Player not found"
	// errSpectatorNoTeam is the error of a move of a spectator
	errSpectatorNoTeam teamTargetError = "A spectator has no team"
	// errNoTeams is the error of a move in a room without teams
	errNoTeams roomConflict = "This room has no teams"
	// errTeamsFixedInTraining is the error of a move in a stepped room, whose players keep the
	// teams they joined, with or without teams
	errTeamsFixedInTraining roomConflict = "Teams are fixed in a training room"
	// errTeamLeftEmpty is the error of a move of the last player of a team once a match is on
	errTeamLeftEmpty roomConflict = "A team cannot be left empty"
)

// setTeamLocked puts a player of a match room with teams on the team that target gives for the
// team it is on in the next round, by the rules that a player's own switch and a move of the game
// master share, and reports whether anything changed. Outside the rounds the change is done at
// once. While a round is played it is queued for the start of the next round (see
// applyQueuedTeams), as is one that would leave a team without players before the queued changes
// are done; a change back to the player's own team drops the queued one. It refuses, in this
// order, a player that is not in the room, a spectator, a stepped room, whose teams are fixed, a
// room without teams, and in any phase but waiting one that would leave a team empty in the next
// round. A player that has its target already stays, with no error, also when it is the last of it.
// Otherwise the team is free to choose, also one that is bigger already. The caller must hold
// simLock, and not LockObject.
func (r *GameRoom) setTeamLocked(playerID string, target func(from int) int) (bool, error) {
	r.LockObject.Lock()
	connected, inRoom := r.Players[playerID]
	r.LockObject.Unlock()
	if !inRoom {
		return false, errPlayerNotInRoom
	}
	// A spectator has no object
	obj, _ := r.ObjectManager.GetObject(playerID)
	player, ok := obj.(*game_objects.PlayerGameObject)
	if connected.IsSpectator || !ok {
		return false, errSpectatorNoTeam
	}
	if r.IsStepped() {
		return false, errTeamsFixedInTraining
	}
	m := r.match
	if m == nil || !m.teams {
		return false, errNoTeams
	}
	from := player.NextRoundTeam()
	team := target(from)
	if from == team {
		return false, nil
	}
	if m.phase == types.MatchPhaseWaiting {
		player.SetTeam(team)
		return true, nil
	}
	if r.nextRoundTeamSize(from) <= 1 {
		return false, errTeamLeftEmpty
	}
	if m.phase == types.MatchPhasePlaying || len(r.teamMembers(player.Team())) <= 1 {
		player.QueueTeam(team)
	} else {
		player.SetTeam(team)
	}
	return true, nil
}

// otherTeam returns the team that is not team.
func otherTeam(team int) int {
	if team == game_objects.Team1 {
		return game_objects.Team2
	}
	return game_objects.Team1
}

// switchTeam moves a player of a match room with teams to the team that it is not on in the next
// round, by the rules of setTeamLocked, and reports whether anything changed. A refused switch is
// dropped without an answer, so the reason of a refusal is not needed.
func (r *GameRoom) switchTeam(playerID string) bool {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	changed, err := r.setTeamLocked(playerID, otherTeam)
	return changed && err == nil
}

// movePlayerTeam puts the player with the ID given on team, for the game master with the ID
// masterID, by the rules of setTeamLocked, and reports whether anything changed. The check of the
// game master and the move are one hold of simLock, so a role lost meanwhile moves nobody.
func (r *GameRoom) movePlayerTeam(masterID, playerID string, team int) (bool, error) {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	if r.GameMasterID() != masterID {
		return false, errNotGameMaster
	}
	return r.setTeamLocked(playerID, func(int) int { return team })
}

const (
	// errNoMatch is the error of a pause or resume in free play
	errNoMatch roomConflict = "A room in free play has no match to pause"
	// errTrainingNoMatch is the error of a pause or resume in a training room
	errTrainingNoMatch roomConflict = "A training room has no match to pause"
	// errPauseOutsideMatchOver is the error of a pause in any phase but match_over
	errPauseOutsideMatchOver roomConflict = "A match pauses only at its end"
	// errNotPaused is the error of a resume in any phase but paused
	errNotPaused roomConflict = "The match is not paused"
)

// pauseMatch holds a match room that is in match_over in paused, for the player with the ID
// given, which must be the game master. The check of the game master and of the phase and the
// pause are one hold of simLock. The winner and the awards of the match stay.
func (r *GameRoom) pauseMatch(playerID string) error {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	if r.GameMasterID() != playerID {
		return errNotGameMaster
	}
	m := r.match
	if m == nil {
		return errNoMatch
	}
	if m.phase != types.MatchPhaseMatchOver {
		return errPauseOutsideMatchOver
	}
	m.phase = types.MatchPhasePaused
	m.phaseStart = r.clock.Now()
	m.unsent = true
	m.pausedBy = playerID
	return nil
}

// resumeMatch ends the pause of a match room for the player with the ID given, which must be the
// game master, as the end of match_over would: with a new match, or waiting with fewer than two
// players. The new match plays by the settings of now, with any that waited since match_over.
func (r *GameRoom) resumeMatch(playerID string) error {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	if r.GameMasterID() != playerID {
		return errNotGameMaster
	}
	m := r.match
	if m == nil {
		return errNoMatch
	}
	if m.phase != types.MatchPhasePaused {
		return errNotPaused
	}
	r.endMatchOver(r.clock.Now())
	return nil
}

// pauseHolderGone reports whether the game master that paused the match no longer holds the
// pause: the role has passed, it has left the room, or it has had no connection for
// GameMasterTimeout, also when there is no candidate for the role. The caller must hold simLock,
// and not LockObject.
func (r *GameRoom) pauseHolderGone() bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	holder, inRoom := r.Players[r.match.pausedBy]
	if r.gameMasterID != r.match.pausedBy || !inRoom {
		return true
	}
	return !holder.connected && r.now().Sub(holder.lostConnectionAt) >= GameMasterTimeout
}
