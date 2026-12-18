package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// matchTest plays a match room on a manual clock, with the players "killer" and "victim"
// and any that a test adds.
type matchTest struct {
	t     *testing.T
	room  *GameRoom
	clock *simclock.ManualClock
	// arrows counts the arrows placed so far, for their IDs
	arrows int
}

// newCountdownTest returns a match whose first countdown has just started.
func newCountdownTest(t *testing.T, roundsToWin int, otherPlayers ...string) *matchTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, WithRounds(roundsToWin))
	m := &matchTest{t: t, room: room, clock: clock}
	for _, id := range otherPlayers {
		m.join(id)
	}
	m.assertPhase(types.MatchPhaseWaiting, 0)
	m.tick(0)
	m.assertPhase(types.MatchPhaseCountdown, 1)
	return m
}

// newMatchTest returns a match whose first round is being played.
func newMatchTest(t *testing.T, roundsToWin int, otherPlayers ...string) *matchTest {
	t.Helper()
	m := newCountdownTest(t, roundsToWin, otherPlayers...)
	m.playRound(1)
	return m
}

// playRound ticks through the countdown of a round, which has just started.
func (m *matchTest) playRound(round int) {
	m.t.Helper()
	m.assertPhase(types.MatchPhaseCountdown, round)
	runTicks(m.room, m.clock, roundCountdown)
	m.assertPhase(types.MatchPhasePlaying, round)
}

func (m *matchTest) join(id string) {
	m.t.Helper()
	addPlayer(m.t, m.room, id)
}

// tick moves the clock by d and applies one game tick.
func (m *matchTest) tick(d time.Duration) {
	m.clock.Advance(d)
	applyEvent(m.room, roomTick(m.room))
}

// shoot puts an arrow in flight on victim, so that the next tick kills it.
func (m *matchTest) shoot(killer, victim string) {
	m.t.Helper()
	m.arrows++
	target := roomPlayer(m.t, m.room, victim)
	// Clear of the others, so that the arrow meets nobody else
	placePlayer(m.room, target, 300+20*float64(m.arrows%10), 200)
	x, y := playerXY(m.t, target)
	placeArrow(m.room, fmt.Sprintf("shot-%d", m.arrows), roomPlayer(m.t, m.room, killer), x, y, false)
}

// kill makes killer shoot victim in the tick it applies.
func (m *matchTest) kill(killer, victim string) {
	m.t.Helper()
	m.shoot(killer, victim)
	m.tick(0)
	m.assertDead(victim, true)
}

func (m *matchTest) assertPhase(phase types.MatchPhase, round int) {
	m.t.Helper()
	if got := m.room.match; got.phase != phase || got.round != round {
		m.t.Fatalf("phase %s in round %d, want %s in round %d", got.phase, got.round, phase, round)
	}
}

func (m *matchTest) assertWinner(id string) {
	m.t.Helper()
	if got := m.room.match; got.winnerID != id || got.winnerName != id {
		m.t.Errorf("winner %q named %q, want %q", got.winnerID, got.winnerName, id)
	}
}

func (m *matchTest) assertWins(want map[string]int) {
	m.t.Helper()
	if got := m.room.match.wins; !reflect.DeepEqual(got, want) {
		m.t.Errorf("wins = %v, want %v", got, want)
	}
}

func (m *matchTest) assertDead(id string, want bool) {
	m.t.Helper()
	if got := playerDead(m.t, roomPlayer(m.t, m.room, id)); got != want {
		m.t.Errorf("%s dead = %v, want %v", id, got, want)
	}
}

// assertPlaced checks that the players have just been placed: alive at a spawn location
// with all their arrows, and with no arrow left in the room.
func (m *matchTest) assertPlaced(ids ...string) {
	m.t.Helper()
	for _, id := range ids {
		m.assertDead(id, false)
		playerSpawn(m.t, m.room, id)
		if got := storedArrowCount(m.t, roomPlayer(m.t, m.room, id)); got != constants.PlayerStartingArrows {
			m.t.Errorf("%s has %d arrows, want %d", id, got, constants.PlayerStartingArrows)
		}
	}
	if flying, grounded := usableArrows(m.room); flying+grounded != 0 {
		m.t.Errorf("%d arrows on the map, want none", flying+grounded)
	}
}

func TestMatch_RoundWon_ScoresAndRestarts(t *testing.T) {
	t.Parallel()
	m := newCountdownTest(t, 2)
	m.assertPlaced("killer", "victim")
	m.playRound(1)

	m.kill("killer", "victim") // the victim drops an arrow
	placeArrow(m.room, "late", roomPlayer(t, m.room, "killer"), openX, openY, true)
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 1})
	roomPlayer(t, m.room, "killer").SetState(constants.StateArrowCount, 1)

	m.tick(roundOverTime - time.Millisecond)
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertDead("victim", true)

	m.tick(time.Millisecond)
	m.assertPhase(types.MatchPhaseCountdown, 2)
	m.assertPlaced("killer", "victim")
	m.assertWinner("")
	m.assertWins(map[string]int{"killer": 1})
	m.playRound(2)
}

// The client's replay of a winning kill needs 2.8 s of it: it starts after 0.4 s and shows 1.2 s
// at half speed (REPLAY_DELAY_MS, REPLAY_BEFORE_MS, REPLAY_AFTER_MS and REPLAY_SPEED in
// frontend/public/Constants.js).
func TestMatch_RoundOver_LastsThreeSeconds(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2)
	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhaseRoundOver, 1)

	m.tick(3*time.Second - time.Millisecond)
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.tick(time.Millisecond)
	m.assertPhase(types.MatchPhaseCountdown, 2)
}

func TestMatch_LastRoundWon_StartsNewMatch(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2)
	dash(m.room, "killer")
	m.kill("killer", "victim")
	m.tick(roundOverTime)
	m.playRound(2)
	dash(m.room, "killer")
	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhaseMatchOver, 2)
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 2})
	// They add up over the match
	assertStats(t, m.room, "killer", PlayerStats{Kills: 2, ActionCounts: game_objects.ActionCounts{Dashes: 2}})
	assertStats(t, m.room, "victim", PlayerStats{Deaths: 2})

	m.tick(matchOverTime - time.Millisecond)
	m.assertPhase(types.MatchPhaseMatchOver, 2)

	m.tick(time.Millisecond)
	m.assertPhase(types.MatchPhaseCountdown, 1)
	m.assertPlaced("killer", "victim")
	m.assertWinner("")
	m.assertWins(map[string]int{})
	assertStats(t, m.room, "killer", PlayerStats{})
	assertStats(t, m.room, "victim", PlayerStats{})
	m.playRound(1)
}

func TestMatch_Draw_NobodyScores(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		end  func(m *matchTest)
	}{
		{
			name: "both die in one tick",
			end: func(m *matchTest) {
				m.shoot("killer", "victim")
				m.shoot("victim", "killer")
				m.tick(0)
				m.assertDead("killer", true)
				m.assertDead("victim", true)
			},
		},
		{
			name: "time runs out",
			end: func(m *matchTest) {
				m.tick(roundTimeLimit - time.Millisecond)
				m.assertPhase(types.MatchPhasePlaying, 1)
				m.tick(time.Millisecond)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := newMatchTest(t, 2)
			tt.end(m)
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			m.assertWinner("")
			m.assertWins(map[string]int{})

			m.tick(roundOverTime)
			m.assertPhase(types.MatchPhaseCountdown, 2)
			m.assertPlaced("killer", "victim")
			m.playRound(2)
		})
	}
}

func TestMatch_ThreePlayers_LastOneStanding(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2, "third")

	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhasePlaying, 1)
	m.tick(2 * constants.PlayerRespawnTimeSec * time.Second)
	m.assertPhase(types.MatchPhasePlaying, 1)
	m.assertDead("victim", true)
	m.assertWins(map[string]int{})

	m.kill("third", "killer")
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("third")
	m.assertWins(map[string]int{"third": 1})

	m.tick(roundOverTime)
	m.assertPlaced("killer", "victim", "third")
}

func TestMatch_JoinMidRound_WaitsForNextRound(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 2)
	m.tick(time.Second)
	m.join("third")
	m.assertDead("third", true)
	m.tick(constants.PlayerRespawnTimeSec * time.Second)
	m.assertDead("third", true)
	m.assertPhase(types.MatchPhasePlaying, 1)

	// Were the third alive, the round would go on
	m.kill("killer", "victim")
	m.assertWinner("killer")
	m.assertWins(map[string]int{"killer": 1})
	m.join("fourth")
	m.assertDead("fourth", true)

	m.tick(roundOverTime)
	m.assertPhase(types.MatchPhaseCountdown, 2)
	m.assertPlaced("killer", "victim", "third", "fourth")
	m.playRound(2)
}

func TestMatch_Spectator_IsNoPlayer(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithRounds(2))
	m := &matchTest{t: t, room: room, clock: clock}
	m.room.RemovePlayer("victim")
	if _, err := AddPlayerToGame(room, "spectator", room.Password, true); err != nil {
		t.Fatal(err)
	}
	m.tick(testTickInterval)
	m.assertPhase(types.MatchPhaseWaiting, 0)

	m.join("victim")
	m.tick(testTickInterval)
	m.playRound(1)
	var scored []string
	for _, score := range room.matchInfo().Scores {
		scored = append(scored, score.PlayerID)
	}
	if want := []string{"killer", "victim"}; !slices.Equal(scored, want) {
		t.Errorf("scores of %v, want %v", scored, want)
	}

	m.room.RemovePlayer("victim")
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	m.assertWinner("killer")
	m.tick(matchOverTime)
	m.assertPhase(types.MatchPhaseWaiting, 0)
}

func TestMatch_PlayerLeaves_EndsOrWaits(t *testing.T) {
	t.Parallel()

	t.Run("one of three", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name       string
			leaver     string // after the victim died
			wantPhase  types.MatchPhase
			wantWinner string
		}{
			{name: "two still live", leaver: "", wantPhase: types.MatchPhasePlaying},
			{name: "a dead one leaves", leaver: "victim", wantPhase: types.MatchPhasePlaying},
			{name: "a living one leaves", leaver: "third", wantPhase: types.MatchPhaseRoundOver, wantWinner: "killer"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				m := newMatchTest(t, 2, "third")
				m.kill("killer", "victim")
				if tt.leaver != "" {
					m.room.RemovePlayer(tt.leaver)
				}
				m.tick(testTickInterval)
				m.assertPhase(tt.wantPhase, 1)
				m.assertWinner(tt.wantWinner)
			})
		}
	})

	t.Run("one of two", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name        string
			inCountdown bool
			prepare     func(m *matchTest)
			leaver      string
			stays       string
		}{
			{name: "in the countdown", inCountdown: true, prepare: func(*matchTest) {}, leaver: "victim", stays: "killer"},
			{name: "both alive", prepare: func(*matchTest) {}, leaver: "victim", stays: "killer"},
			{
				name:    "between rounds, the one that lost stays",
				prepare: func(m *matchTest) { m.kill("killer", "victim") },
				leaver:  "killer",
				stays:   "victim",
			},
			{
				name:    "between rounds, the one that won stays",
				prepare: func(m *matchTest) { m.kill("killer", "victim") },
				leaver:  "victim",
				stays:   "killer",
			},
			{
				name: "in the round, the dead one stays",
				prepare: func(m *matchTest) {
					// Alone, the killer has won the round only at the end of a tick
					roomPlayer(m.t, m.room, "victim").StartDead()
				},
				leaver: "killer",
				stays:  "victim",
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				m := newCountdownTest(t, 2)
				if tt.inCountdown {
					m.tick(roundCountdown / 2)
				} else {
					m.playRound(1)
				}
				tt.prepare(m)
				m.room.RemovePlayer(tt.leaver)
				// At once: who joins now does not bring the match back
				m.assertPhase(types.MatchPhaseMatchOver, 1)
				m.assertWinner(tt.stays)
				m.join("again")
				m.assertDead("again", true)
				m.tick(testTickInterval)
				m.assertPhase(types.MatchPhaseMatchOver, 1)
				m.room.RemovePlayer("again")
				m.assertWinner(tt.stays)

				m.tick(matchOverTime)
				m.assertPhase(types.MatchPhaseWaiting, 0)
				m.assertPlaced(tt.stays)
				m.assertWinner("")
				m.assertWins(map[string]int{})

				m.join("next")
				m.assertDead("next", false)
				m.tick(testTickInterval)
				m.playRound(1)
			})
		}
	})

	t.Run("the one left in the countdown can act", func(t *testing.T) {
		t.Parallel()
		m := newCountdownTest(t, 2)
		pressKey(m.room, "killer", "D")
		m.room.RemovePlayer("victim")
		if dx := roomPlayer(t, m.room, "killer").GetState()[constants.StateDx]; dx != walkPxPerSec {
			t.Errorf("the player that holds D has dx %v, want %v", dx, walkPxPerSec)
		}
		dash(m.room, "killer")
		assertAir(t, m.room, "killer", true, 1)
	})

	t.Run("the awards go to who is still there", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 2)
		dash(m.room, "killer")
		shoot(t, m.room, "victim", openX, openY)
		m.room.RemovePlayer("victim")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.assertWinner("killer")
		m.assertAwards(award(types.AwardDashes, "killer", 1))
	})

	t.Run("the winner, after the match", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 1)
		m.kill("killer", "victim")
		m.room.RemovePlayer("killer")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.assertWinner("killer")
	})

	t.Run("everybody", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 1)
		m.room.RemovePlayer("killer")
		m.room.RemovePlayer("victim")
		m.tick(matchOverTime)
		m.assertPhase(types.MatchPhaseWaiting, 0)
	})
}

func TestMatch_KillAfterRound_DoesNotScore(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		phase       types.MatchPhase
		roundsToWin int
	}{
		{phase: types.MatchPhaseRoundOver, roundsToWin: 2},
		{phase: types.MatchPhaseMatchOver, roundsToWin: 1},
	} {
		t.Run(string(tt.phase), func(t *testing.T) {
			t.Parallel()
			m := newMatchTest(t, tt.roundsToWin)
			m.kill("killer", "victim")
			m.assertPhase(tt.phase, 1)

			m.clock.Advance(testTickInterval)
			m.kill("victim", "killer")
			m.assertPhase(tt.phase, 1)
			m.assertWinner("killer")
			m.assertWins(map[string]int{"killer": 1})
		})
	}
}

// A player alone in the room can still be hit by an arrow of one who left.
func TestMatch_DeathWhileWaiting_Respawns(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithRounds(2))
	m := &matchTest{t: t, room: room, clock: clock}
	m.shoot("killer", "victim")
	room.RemovePlayer("killer")
	m.tick(0)
	m.assertPhase(types.MatchPhaseWaiting, 0)
	m.assertDead("victim", true)

	m.tick(constants.PlayerRespawnTimeSec*time.Second - time.Millisecond)
	m.assertDead("victim", true)
	m.tick(time.Millisecond)
	m.assertDead("victim", false)
}

// Every round, two players who cannot miss each other shoot at once while others join and
// leave: the round is a draw if nobody else lived, and has one winner at most.
func TestMatch_ConcurrentTicks_ScoreOnce(t *testing.T) {
	t.Parallel()
	const rounds, workersPerKind = 60, 8
	m := newMatchTest(t, MaxRoundsToWin)
	room := m.room

	totalWins := func() int {
		total := 0
		for _, wins := range room.match.wins {
			total += wins
		}
		return total
	}
	for i := range rounds {
		round, winsBefore := room.match.round, totalWins()
		bothDie := i%2 == 0
		m.shoot("killer", "victim")
		if bothDie {
			m.shoot("victim", "killer")
		}
		m.clock.Advance(testTickInterval)

		var applied atomic.Int32
		runConcurrently(3*workersPerKind, func(worker int) {
			switch worker % 3 {
			case 0:
				applyEvent(room, roomTick(room))
				applied.Add(1)
			case 1:
				// Dead until the next round, so it changes no result
				id := fmt.Sprintf("joined-%d-%d", i, worker)
				addPlayer(t, room, id)
				room.RemovePlayer(id)
			case 2:
				fullUpdate(room)
			}
		})
		if applied.Load() != workersPerKind {
			t.Fatalf("%d ticks applied, want %d", applied.Load(), workersPerKind)
		}

		wantWins := 1
		if bothDie {
			wantWins = 0
		}
		if got := totalWins() - winsBefore; got != wantWins {
			t.Fatalf("round %d of the test gave %d wins, want %d", i, got, wantWins)
		}
		if bothDie {
			m.assertWinner("")
			m.assertPhase(types.MatchPhaseRoundOver, round)
		} else {
			m.assertWinner("killer")
		}

		// Arrows of the round that are still in flight or about to leave a bow
		placeArrow(room, fmt.Sprintf("left-%d", i), roomPlayer(t, room, "killer"), openX, openY, false)
		applyEvent(room, leftClick(room.ID, "killer", true))
		m.clock.Advance(matchOverTime)
		runConcurrently(2*workersPerKind, func(worker int) {
			if worker%2 == 0 {
				applyEvent(room, roomTick(room))
			} else {
				applyEvent(room, leftClick(room.ID, "killer", false))
			}
		})
		if room.match.phase != types.MatchPhaseCountdown {
			t.Fatalf("phase %s, want the countdown of the next round", room.match.phase)
		}
		m.assertPlaced("killer", "victim")
		m.playRound(room.match.round)
	}
}

func TestMatch_PhaseChange_AlwaysSent(t *testing.T) {
	t.Parallel()
	// The objects of a room with everybody dead do not change
	m := newMatchTest(t, 1)
	m.shoot("killer", "victim")
	m.shoot("victim", "killer")
	// tick returns the update the server sends for one tick, d later
	tick := func(d time.Duration) *types.GameUpdate {
		m.clock.Advance(d)
		return eventUpdate(m.room, roomTick(m.room))
	}
	assertSent := func(update *types.GameUpdate, want types.MatchStateInfo) {
		t.Helper()
		if update == nil {
			t.Fatalf("no update for phase %s", want.Phase)
		}
		if !update.FullUpdate || update.Seq == 0 || len(update.ObjectStates) <= len(want.Scores) {
			t.Errorf("full update = %v, seq %d, with %d objects, want a full one with the map too", update.FullUpdate, update.Seq, len(update.ObjectStates))
		}
		if !reflect.DeepEqual(update.Match, &want) {
			t.Errorf("match = %+v, want %+v", update.Match, want)
		}
	}
	scores := func(killer, victim int) []types.MatchScore {
		return []types.MatchScore{{PlayerID: "killer", Name: "killer", Wins: killer}, {PlayerID: "victim", Name: "victim", Wins: victim}}
	}

	draw := tick(testTickInterval)
	assertSent(draw, types.MatchStateInfo{Phase: types.MatchPhaseRoundOver, Round: 1, RoundsToWin: 1, Scores: scores(0, 0)})
	deaths := 0
	for _, event := range draw.Events {
		if event.Type == "player_died" {
			deaths++
		}
	}
	if deaths != 2 {
		t.Errorf("%d deaths in the update of the draw, want 2", deaths)
	}

	// The arrows that were used leave, and the dropped ones stay
	tick(testTickInterval)
	for range 3 {
		if update := tick(testTickInterval); update != nil {
			t.Errorf("an update with nothing to say: %+v", update)
		}
	}

	countdownEnd := func() int64 { return m.clock.Now().Add(roundCountdown).UnixMilli() }
	countdown := tick(roundOverTime)
	assertSent(countdown, types.MatchStateInfo{Phase: types.MatchPhaseCountdown, Round: 2, RoundsToWin: 1, CountdownEndMs: countdownEnd(), Scores: scores(0, 0)})
	runTicks(m.room, m.clock, roundCountdown-testTickInterval)
	assertSent(tick(testTickInterval), types.MatchStateInfo{Phase: types.MatchPhasePlaying, Round: 2, RoundsToWin: 1, Scores: scores(0, 0)})
	m.shoot("killer", "victim")
	assertSent(tick(testTickInterval), types.MatchStateInfo{
		Phase: types.MatchPhaseMatchOver, Round: 2, RoundsToWin: 1, WinnerID: "killer", WinnerName: "killer", Scores: scores(1, 0),
	})
	if update := tick(testTickInterval); update == nil || update.FullUpdate {
		t.Errorf("the update after a phase change = %+v, want a partial one", update)
	}

	// A leave changes the phase outside of a tick
	newMatch := tick(matchOverTime)
	assertSent(newMatch, types.MatchStateInfo{Phase: types.MatchPhaseCountdown, Round: 1, RoundsToWin: 1, CountdownEndMs: countdownEnd(), Scores: scores(0, 0)})
	m.room.RemovePlayer("killer")
	victimScore := scores(0, 0)[1:]
	assertSent(tick(testTickInterval), types.MatchStateInfo{
		Phase: types.MatchPhaseMatchOver, Round: 1, RoundsToWin: 1, WinnerID: "victim", WinnerName: "victim", Scores: victimScore,
	})
	assertSent(tick(matchOverTime), types.MatchStateInfo{Phase: types.MatchPhaseWaiting, RoundsToWin: 1, Scores: victimScore})
}

// Clients get the full update of a phase change as it was built, with the events of its
// tick. Building it again at the time it is sent would lose them.
func TestMatch_PhaseChange_ReachesClientWithEvents(t *testing.T) {
	t.Parallel()
	s := NewServer()
	m := newMatchTest(t, 2)
	s.roomManager.AddGameRoom(m.room) // no tick loop: the test sends every event
	httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
	t.Cleanup(httpServer.Close)
	player, _ := m.room.GetPlayer("victim")
	client := connectPlayer(t, httpServer.URL, m.room, player)

	m.shoot("killer", "victim")
	s.processEvent(m.room, roomTick(m.room))

	if err := client.ws.SetReadDeadline(time.Now().Add(10 * time.Second)); err != nil {
		t.Fatal(err)
	}
	for {
		var msg types.Message
		if err := client.ws.ReadJSON(&msg); err != nil {
			t.Fatalf("waiting for the end of the round: %v", err)
		}
		if msg.Type != "GameState" {
			continue
		}
		var update types.GameUpdate
		if err := json.Unmarshal(msg.Payload, &update); err != nil {
			t.Fatal(err)
		}
		if update.Match == nil {
			t.Fatal("an update without the match")
		}
		// The rejoin asked for a full update too, which may be read after the tick
		if !slices.ContainsFunc(update.Events, func(e types.GameUpdateEvent) bool { return e.Type == "player_died" }) {
			continue
		}
		if !update.FullUpdate || update.Match.Phase != types.MatchPhaseRoundOver || update.Match.WinnerID != "killer" {
			t.Errorf("full update = %v with match %+v, want a full one with the win", update.FullUpdate, update.Match)
		}
		return
	}
}

func TestPlayerEffects_Cleared(t *testing.T) {
	t.Parallel()
	match := []RoomOption{WithRounds(3)}
	for name, tt := range map[string]struct {
		opts []RoomOption
		end  func(m *matchTest)
	}{
		"death": {opts: match, end: func(m *matchTest) { m.kill("killer", "victim") }},
		"reset": {end: func(m *matchTest) { m.room.Reset() }},
		"new round": {opts: match, end: func(m *matchTest) {
			m.kill("victim", "killer")
			runTicks(m.room, m.clock, roundOverTime)
			m.playRound(2)
		}},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, tt.opts...)
			victim := roomPlayer(t, room, "victim")
			effects := func() map[string]float64 {
				return victim.GetState()[constants.StateEffects].(map[string]float64)
			}
			if got := effects(); got == nil || len(got) != 0 {
				t.Errorf("a new player has effects %v, want an empty map", got)
			}

			// The first tick starts a match, which resets the players, and its countdown
			runTicks(room, clock, testTickInterval+roundCountdown)
			victim.SetState(constants.StateEffects, map[string]float64{"a": 0, "b": 1e15})
			runTicks(room, clock, testTickInterval)
			if got := effects(); len(got) != 2 {
				t.Errorf("effects %v after a tick, want both", got)
			}
			tt.end(&matchTest{t: t, room: room, clock: clock})
			if got := effects(); got == nil || len(got) != 0 {
				t.Errorf("effects %v, want an empty map", got)
			}
		})
	}
}

func (m *matchTest) assertAwards(want ...types.MatchAward) {
	m.t.Helper()
	m.room.simLock.Lock()
	got := m.room.matchInfo().Awards
	m.room.simLock.Unlock()
	if len(got) == 0 && len(want) == 0 {
		return
	}
	if !reflect.DeepEqual(got, want) {
		m.t.Errorf("awards = %+v, want %+v", got, want)
	}
}

// award is the award of kind for the player id, whose name is its ID in the tests.
func award(kind, id string, count int) types.MatchAward {
	return types.MatchAward{Kind: kind, PlayerID: id, Name: id, Count: count}
}

func TestMatch_Awards(t *testing.T) {
	t.Parallel()

	counts := func(id string, stats PlayerStats) awardee { return awardee{id: id, name: id, stats: stats} }
	actions := func(catches, stomps, shots, dashes, selfKills int) PlayerStats {
		return PlayerStats{SelfKills: selfKills, ActionCounts: game_objects.ActionCounts{
			Catches: catches, StompKills: stomps, ArrowsShot: shots, Dashes: dashes,
		}}
	}
	tests := []struct {
		name    string
		players []awardee
		want    []types.MatchAward
	}{
		{
			name: "different counts",
			players: []awardee{
				counts("ann", actions(3, 0, 9, 1, 2)),
				counts("bob", actions(1, 2, 4, 7, 0)),
				counts("cy", actions(0, 1, 5, 2, 1)),
			},
			want: []types.MatchAward{
				award(types.AwardCatches, "ann", 3),
				award(types.AwardStomps, "bob", 2),
				award(types.AwardShots, "ann", 9),
				award(types.AwardDashes, "bob", 7),
				award(types.AwardSelfKills, "ann", 2),
			},
		},
		{
			name: "the highest counts are tied",
			players: []awardee{
				counts("ann", actions(2, 1, 4, 0, 1)),
				counts("bob", actions(2, 0, 3, 0, 0)),
				counts("cy", actions(1, 0, 4, 0, 1)),
			},
			want: []types.MatchAward{award(types.AwardStomps, "ann", 1)},
		},
		{
			name: "a tie below the highest count",
			players: []awardee{
				counts("ann", actions(1, 0, 0, 0, 0)),
				counts("bob", actions(1, 0, 0, 0, 0)),
				counts("cy", actions(2, 0, 0, 0, 0)),
			},
			want: []types.MatchAward{award(types.AwardCatches, "cy", 2)},
		},
		{
			name:    "all counts are 0",
			players: []awardee{counts("ann", PlayerStats{Kills: 3}), counts("bob", PlayerStats{Deaths: 3})},
			want:    nil,
		},
		{
			name:    "one player",
			players: []awardee{counts("ann", actions(0, 0, 1, 0, 0))},
			want:    []types.MatchAward{award(types.AwardShots, "ann", 1)},
		},
		{name: "no players", want: nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if got := awardsFor(tt.players); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("awards = %+v, want %+v", got, tt.want)
			}
		})
	}

	t.Run("given when a match is won", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 2)
		dash(m.room, "killer")
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.assertAwards()
		m.tick(roundOverTime)
		m.playRound(2)
		m.assertAwards()
		shoot(t, m.room, "victim", openX, openY)
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseMatchOver, 2)
		m.assertAwards(award(types.AwardShots, "victim", 1), award(types.AwardDashes, "killer", 1))
	})

	t.Run("a match without any has no awards", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 1)
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.room.simLock.Lock()
		encoded, err := json.Marshal(m.room.matchInfo())
		m.room.simLock.Unlock()
		if err != nil {
			t.Fatal(err)
		}
		var raw map[string]json.RawMessage
		if err := json.Unmarshal(encoded, &raw); err != nil {
			t.Fatal(err)
		}
		if _, ok := raw["awards"]; ok {
			t.Errorf("match %s carries awards", encoded)
		}
	})
}

func TestMatch_Awards_FixedUntilNextMatch(t *testing.T) {
	t.Parallel()
	m := newMatchTest(t, 1, "third")
	dash(m.room, "killer")
	m.kill("killer", "victim")
	m.kill("killer", "third")
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	want := award(types.AwardDashes, "killer", 1)
	m.assertAwards(want)

	// The winner goes on playing, and a player leaves
	m.tick(time.Second)
	shoot(t, m.room, "killer", openX, openY)
	dash(m.room, "killer")
	assertStats(t, m.room, "killer", PlayerStats{Kills: 2, ActionCounts: game_objects.ActionCounts{ArrowsShot: 1, Dashes: 2}})
	m.room.RemovePlayer("victim")
	m.tick(testTickInterval)
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	m.assertAwards(want)

	m.tick(matchOverTime)
	m.assertPhase(types.MatchPhaseCountdown, 1)
	m.assertAwards()
	assertStats(t, m.room, "killer", PlayerStats{})
	assertStats(t, m.room, "third", PlayerStats{})

	m.playRound(1)
	dash(m.room, "third")
	m.kill("third", "killer")
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	m.assertAwards(award(types.AwardDashes, "third", 1))
}
