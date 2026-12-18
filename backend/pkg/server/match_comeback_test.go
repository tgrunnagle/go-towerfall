package server

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/types"
)

// killThroughShield makes killer kill victim, first popping a shield the victim has and waiting
// out the grace after it.
func (m *matchTest) killThroughShield(killer, victim string) {
	m.t.Helper()
	m.shoot(killer, victim)
	m.tick(0)
	if playerDead(m.t, roomPlayer(m.t, m.room, victim)) {
		return
	}
	m.tick(shieldGrace + time.Millisecond)
	m.kill(killer, victim)
}

// winRound plays the round that has just started to a win by winner, which kills every other
// player.
func (m *matchTest) winRound(round int, winner string, players []string) {
	m.t.Helper()
	m.playRound(round)
	for _, player := range players {
		if player != winner {
			m.killThroughShield(winner, player)
		}
	}
}

// endRoundWait ticks on from the end of a round or match to the countdown of the next round.
func (m *matchTest) endRoundWait() {
	m.t.Helper()
	if m.room.match.phase == types.MatchPhaseMatchOver {
		m.tick(matchOverTime)
	} else {
		m.assertPhase(types.MatchPhaseRoundOver, m.room.match.round)
		m.tick(roundOverTime)
	}
}

func TestMatch_ComebackShield(t *testing.T) {
	t.Parallel()
	twoPlayers := []string{"killer", "victim"}
	tests := []struct {
		name        string
		roundsToWin int
		noItemDrops bool
		players     []string
		// winners are the winners of the rounds played before the one checked
		winners []string
		// afterWins, if set, runs after the last of those rounds ends, before the next starts
		afterWins func(m *matchTest)
		// wantRound is the number of the round checked, in the match that is played then
		wantRound   int
		wantShields map[string]bool
	}{
		{
			name:        "2 to 0 shields the one behind",
			roundsToWin: 3, players: twoPlayers, winners: []string{"killer", "killer"},
			wantRound: 3, wantShields: map[string]bool{"killer": false, "victim": true},
		},
		{
			name:        "2 to 1 shields nobody",
			roundsToWin: 3, players: twoPlayers, winners: []string{"killer", "victim", "killer"},
			wantRound: 4, wantShields: map[string]bool{"killer": false, "victim": false},
		},
		{
			name:        "1 to 0 shields nobody",
			roundsToWin: 3, players: twoPlayers, winners: []string{"killer"},
			wantRound: 2, wantShields: map[string]bool{"killer": false, "victim": false},
		},
		{
			// The victim won round 3 with the shield it got at 2 to 0, and did not use it
			name:        "an unused shield is gone once the player is no longer 2 behind",
			roundsToWin: 3, players: twoPlayers, winners: []string{"killer", "killer", "victim"},
			wantRound: 4, wantShields: map[string]bool{"killer": false, "victim": false},
		},
		{
			// The killer popped the shield of round 3 and won it
			name:        "3 to 0 gives one shield again",
			roundsToWin: 5, players: twoPlayers, winners: []string{"killer", "killer", "killer"},
			wantRound: 4, wantShields: map[string]bool{"killer": false, "victim": true},
		},
		{
			name:        "every player 2 behind the one with the most",
			roundsToWin: 5, players: []string{"killer", "victim", "third"}, winners: []string{"killer", "killer", "victim"},
			wantRound: 4, wantShields: map[string]bool{"killer": false, "victim": false, "third": true},
		},
		{
			name:        "a player that joins at 2 to 0 is 2 behind",
			roundsToWin: 3, players: twoPlayers, winners: []string{"killer", "killer"},
			afterWins: func(m *matchTest) { m.join("late") },
			wantRound: 3, wantShields: map[string]bool{"killer": false, "victim": true, "late": true},
		},
		{
			// The most wins are those of the players in the room
			name:        "nobody is 2 behind once the leader leaves",
			roundsToWin: 5, players: []string{"killer", "victim", "third"}, winners: []string{"killer", "killer"},
			afterWins: func(m *matchTest) { m.room.RemovePlayer("killer") },
			wantRound: 3, wantShields: map[string]bool{"victim": false, "third": false},
		},
		{
			name:        "a room without item drops gives none",
			roundsToWin: 3, noItemDrops: true, players: twoPlayers, winners: []string{"killer", "killer"},
			wantRound: 3, wantShields: map[string]bool{"killer": false, "victim": false},
		},
		{
			name:        "the first round of a new match gives none",
			roundsToWin: 2, players: twoPlayers, winners: []string{"killer", "killer"},
			wantRound: 1, wantShields: map[string]bool{"killer": false, "victim": false},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			opts := []RoomOption{WithRounds(tt.roundsToWin)}
			if !tt.noItemDrops {
				// Of any kind, and none drops during the test
				opts = append(opts, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(time.Hour))
			}
			room, clock := newManualClockRoom(t, nil, opts...)
			m := &matchTest{t: t, room: room, clock: clock}
			for _, id := range tt.players[2:] {
				m.join(id)
			}
			m.tick(0)

			for i, winner := range tt.winners {
				m.winRound(i+1, winner, tt.players)
				if i == len(tt.winners)-1 && tt.afterWins != nil {
					tt.afterWins(m)
				}
				m.endRoundWait()
			}
			m.assertPhase(types.MatchPhaseCountdown, tt.wantRound)
			for id, want := range tt.wantShields {
				m.assertPlaced(id)
				assertShield(t, room, id, want)
			}
		})
	}
}
