package server

import (
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// newTeamCountdownTest returns a match with teams whose first countdown has just started. The
// killer and the third play the victim and the fourth.
func newTeamCountdownTest(t *testing.T, roundsToWin int, opts ...RoomOption) *matchTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, append([]RoomOption{WithRounds(roundsToWin), WithTeams()}, opts...)...)
	m := &matchTest{t: t, room: room, clock: clock}
	m.join("third")
	m.join("fourth")
	m.tick(0)
	m.assertPhase(types.MatchPhaseCountdown, 1)
	return m
}

// newTeamMatchTest returns a match with teams whose first round is being played.
func newTeamMatchTest(t *testing.T, roundsToWin int, opts ...RoomOption) *matchTest {
	t.Helper()
	m := newTeamCountdownTest(t, roundsToWin, opts...)
	m.playRound(1)
	return m
}

// assertTeams checks the team of each player.
func (m *matchTest) assertTeams(want map[string]int) {
	m.t.Helper()
	got := make(map[string]int)
	for _, player := range m.room.playerObjects() {
		got[player.GetID()] = player.Team()
	}
	if !maps.Equal(got, want) {
		m.t.Errorf("teams = %v, want %v", got, want)
	}
}

// assertTeamWinner checks the team that won the round or match that is over, which no player did.
func (m *matchTest) assertTeamWinner(team int) {
	m.t.Helper()
	if got := m.room.match; got.winnerTeam != team || got.winnerID != "" || got.winnerName != "" {
		m.t.Errorf("winner team %d, player %q named %q, want team %d and no player", got.winnerTeam, got.winnerID, got.winnerName, team)
	}
}

func (m *matchTest) assertTeamWins(want map[int]int) {
	m.t.Helper()
	if got := m.room.match.teamWins; !maps.Equal(got, want) {
		m.t.Errorf("team wins = %v, want %v", got, want)
	}
	if got := m.room.match.wins; len(got) != 0 {
		m.t.Errorf("player wins = %v, want none with teams", got)
	}
}

// assertScores checks the scores in the match state that clients get, in join order.
func (m *matchTest) assertScores(want ...types.MatchScore) {
	m.t.Helper()
	if got := m.room.matchInfo().Scores; !slices.Equal(got, want) {
		m.t.Errorf("scores = %v, want %v", got, want)
	}
}

const (
	team1 = game_objects.Team1
	team2 = game_objects.Team2
)

func TestTeams_LastTeamStanding(t *testing.T) {
	t.Parallel()
	m := newTeamMatchTest(t, 2)
	m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team2})

	// One death on each side
	m.kill("killer", "victim")
	m.kill("fourth", "third")
	m.assertPhase(types.MatchPhasePlaying, 1)
	m.assertTeamWins(map[int]int{})

	// The second on one side
	m.kill("killer", "fourth")
	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertTeamWinner(team1)
	m.assertTeamWins(map[int]int{team1: 1})
	m.assertScores(
		types.MatchScore{PlayerID: "killer", Name: "killer", Team: team1, Wins: 1},
		types.MatchScore{PlayerID: "victim", Name: "victim", Team: team2, Wins: 0},
		types.MatchScore{PlayerID: "third", Name: "third", Team: team1, Wins: 1},
		types.MatchScore{PlayerID: "fourth", Name: "fourth", Team: team2, Wins: 0},
	)

	// The team of the dead third won the match with it
	m.tick(roundOverTime)
	m.playRound(2)
	m.assertTeamWinner(game_objects.NoTeam)
	m.kill("killer", "victim")
	m.kill("fourth", "killer")
	m.kill("third", "fourth")
	m.assertPhase(types.MatchPhaseMatchOver, 2)
	m.assertTeamWinner(team1)
	m.assertTeamWins(map[int]int{team1: 2})

	// A new match starts the wins at 0 and keeps the teams
	m.tick(matchOverTime)
	m.assertPhase(types.MatchPhaseCountdown, 1)
	m.assertTeamWins(map[int]int{})
	m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team2})
}

func TestTeams_Draw(t *testing.T) {
	t.Parallel()
	m := newTeamMatchTest(t, 2)
	m.kill("killer", "victim")
	m.kill("fourth", "third")

	// The last players of both teams die in one tick
	m.shoot("killer", "fourth")
	m.shoot("fourth", "killer")
	m.tick(0)
	m.assertDead("killer", true)
	m.assertDead("fourth", true)

	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertTeamWinner(game_objects.NoTeam)
	m.assertTeamWins(map[int]int{})
	m.tick(roundOverTime)
	m.assertPhase(types.MatchPhaseCountdown, 2)
	m.assertPlaced("killer", "victim", "third", "fourth")
}

func TestTeams_EmptyTeam_Rebalanced(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		start func(m *matchTest)
	}{
		{name: "while playing", start: func(m *matchTest) { m.playRound(1) }},
		{name: "in the countdown", start: func(*matchTest) {}},
		{
			name: "after a round",
			start: func(m *matchTest) {
				m.playRound(1)
				m.kill("victim", "killer")
				m.kill("victim", "third")
				m.assertPhase(types.MatchPhaseRoundOver, 1)
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := newTeamCountdownTest(t, 3)
			tt.start(m)
			round := m.room.match.round

			m.room.RemovePlayer("victim")
			m.assertPhase(m.room.match.phase, round)
			if m.room.match.phase == types.MatchPhaseMatchOver {
				t.Fatal("the match is over while both teams have players")
			}
			m.room.RemovePlayer("fourth")
			m.assertPhase(types.MatchPhaseMatchOver, round)
			m.assertTeamWinner(team1)
			// A leave adds no round win, and the team of the leavers had one only after a round
			wantWins := map[int]int{}
			if tt.name == "after a round" {
				wantWins[team2] = 1
			}
			m.assertTeamWins(wantWins)

			// The next match is one against one: the third, who joined last, moves over
			m.tick(matchOverTime)
			m.assertPhase(types.MatchPhaseCountdown, 1)
			m.assertTeams(map[string]int{"killer": team1, "third": team2})
			m.assertPlaced("killer", "third")
			m.playRound(1)
			m.kill("killer", "third")
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			m.assertTeamWinner(team1)
		})
	}
}

func TestTeams_PlayerLeaves(t *testing.T) {
	t.Parallel()

	t.Run("a dead player leaves", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.kill("killer", "victim")
		m.room.RemovePlayer("victim")
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhasePlaying, 1)
		m.kill("third", "fourth")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.assertTeamWinner(team1)
	})

	t.Run("teams of three and one play on", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		// Equal teams: the fifth goes to team 1, and waits for the next round
		m.join("fifth")
		m.assertDead("fifth", true)
		m.room.RemovePlayer("fourth")
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhasePlaying, 1)
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fifth": team1})

		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.assertTeamWinner(team1)

		// Teams do not change during a match
		m.tick(roundOverTime)
		m.assertPlaced("killer", "victim", "third", "fifth")
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fifth": team1})
		m.playRound(2)
		m.kill("victim", "killer")
		m.kill("victim", "third")
		m.assertPhase(types.MatchPhasePlaying, 2)
		m.kill("victim", "fifth")
		m.assertPhase(types.MatchPhaseRoundOver, 2)
		m.assertTeamWinner(team2)
		m.assertTeamWins(map[int]int{team1: 1, team2: 1})

		// A new match keeps them as they are: players choose their teams
		m.tick(roundOverTime)
		m.playRound(3)
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseMatchOver, 3)
		m.tick(matchOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fifth": team1})
	})

	t.Run("joins go to the smaller team", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.room.RemovePlayer("third")
		m.join("fifth")
		m.join("sixth")
		m.join("seventh")
		m.assertTeams(map[string]int{
			"killer": team1, "victim": team2, "fourth": team2,
			"fifth": team1, "sixth": team1, "seventh": team2,
		})
	})
}

func TestTeams_ComebackShield(t *testing.T) {
	t.Parallel()
	// Of any kind, and none drops during the test
	m := newTeamMatchTest(t, 3, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(time.Hour))
	for round := 1; round <= 2; round++ {
		if round > 1 {
			m.tick(roundOverTime)
			m.playRound(round)
		}
		m.kill("killer", "victim")
		m.kill("third", "fourth")
	}
	m.assertTeamWins(map[int]int{team1: 2})
	m.tick(roundOverTime)
	m.assertPhase(types.MatchPhaseCountdown, 3)
	for id, want := range map[string]bool{"killer": false, "third": false, "victim": true, "fourth": true} {
		assertShield(t, m.room, id, want)
	}
}

// newTeamFight returns a match with teams in its first round, where the killer and the third play the
// victim and the fourth, and nobody is near the middle of the map.
func newTeamFight(t *testing.T) *matchTest {
	t.Helper()
	m := newTeamMatchTest(t, 3)
	for _, id := range []string{"killer", "victim", "third", "fourth"} {
		m.assertDead(id, false)
	}
	return m
}

// harms are the ways in which the killer can harm a target, each of which reports whether it did.
// The target stands or hovers where it is put, in the middle of the map, and nobody else is near.
var harms = func() map[string]func(t *testing.T, m *matchTest, target string) bool {
	harms := map[string]func(t *testing.T, m *matchTest, target string) bool{
		"stomp": func(t *testing.T, m *matchTest, target string) bool {
			startStomp(t, m.room,
				stompPlayer{id: "killer", x: openX, y: groundY - 41, dy: fastestFall},
				stompPlayer{id: target, x: openX, y: groundY})
			m.tick(testTickInterval)
			return playerDead(t, roomPlayer(t, m.room, target))
		},
		"blast of a bomb": func(t *testing.T, m *matchTest, target string) bool {
			placePlayer(m.room, roomPlayer(t, m.room, target), besideMine(60), besideMineY)
			dropArrowOf(t, m.room, "bomb", "killer", constants.ItemKindBomb, openX)
			exploded := false
			for range 3 {
				exploded = exploded || len(explosionsIn(tickUpdate(t, m.room, m.clock))) > 0
			}
			if !exploded {
				t.Fatal("the bomb did not explode")
			}
			return playerDead(t, roomPlayer(t, m.room, target))
		},
		"landed mine": func(t *testing.T, m *matchTest, target string) bool {
			landMine(t, m.room, m.clock)
			quietTicks(t, m.room, m.clock, time.Second)
			placePlayer(m.room, roomPlayer(t, m.room, target), besideMine(40), besideMineY)
			exploded := len(explosionsIn(tickUpdate(t, m.room, m.clock))) > 0
			if dead := playerDead(t, roomPlayer(t, m.room, target)); dead != exploded {
				t.Errorf("dead = %v after a tick with an explosion: %v", dead, exploded)
			}
			return exploded
		},
		"hot potato": func(t *testing.T, m *matchTest, target string) bool {
			at := map[string][2]float64{"killer": {openX, openY}, target: {700, openY}}
			tick := func() {
				for id, xy := range at {
					placePlayer(m.room, roomPlayer(t, m.room, id), xy[0], xy[1])
				}
				tickUpdate(t, m.room, m.clock)
			}
			item := game_objects.NewItemGameObject("potato", constants.ItemKindHotPotato, openX, openY)
			m.room.addObject(item)
			tick()
			if !item.Taken() {
				t.Fatal("the killer did not take the hot potato")
			}
			at[target] = [2]float64{openX + contactPx - 1, openY}
			tick()
			effects := roomPlayer(t, m.room, target).GetState()[constants.StateEffects].(map[string]float64)
			_, holds := effects[constants.ItemKindHotPotato]
			return holds
		},
	}
	// An ordinary arrow, and one of every arrow item, flying into the target from the left
	kinds := []string{""}
	for _, kind := range game_objects.ItemKinds() {
		if kind.Type == game_objects.ItemTypeArrow {
			kinds = append(kinds, kind.Kind)
		}
	}
	for _, kind := range kinds {
		name := "ordinary arrow"
		if kind != "" {
			name = kind + " arrow"
		}
		harms[name] = func(t *testing.T, m *matchTest, target string) bool {
			placePlayer(m.room, roomPlayer(t, m.room, target), openX, openY)
			placeArrow(m.room, "arrow", roomPlayer(t, m.room, "killer"), openX-35, openY, false)
			arrow := storedArrow(t, m.room, "arrow")
			arrow.SetState(constants.StateKind, kind)
			swapped := len(swapsIn(tickUpdate(t, m.room, m.clock))) > 0
			// A hit or a catch uses up the arrow
			destroyed, _ := arrow.GetStateValue(constants.StateDestroyed)
			if hit := playerDead(t, roomPlayer(t, m.room, target)) || swapped; hit != (destroyed == true) {
				t.Errorf("hit = %v, but the arrow was used up: %v", hit, destroyed)
			}
			return playerDead(t, roomPlayer(t, m.room, target)) || swapped
		}
	}
	return harms
}()

func TestTeams_NoFriendlyFire(t *testing.T) {
	t.Parallel()
	for name, harm := range harms {
		for target, want := range map[string]bool{"third": false, "victim": true} {
			t.Run(fmt.Sprintf("%s on the %s", name, target), func(t *testing.T) {
				t.Parallel()
				m := newTeamFight(t)
				if target == "third" {
					// A teammate cannot catch the arrow either
					applyEvent(m.room, game_objects.NewGameEvent(m.room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
						"playerId": target, "isDown": true, "button": 2, "x": openX, "y": openY,
					}, 1, nil))
				}
				if got := harm(t, m, target); got != want {
					t.Errorf("harmed = %v, want %v", got, want)
				}
			})
		}
	}
}

func TestTeams_OwnBlast(t *testing.T) {
	t.Parallel()
	m := newTeamFight(t)
	placePlayer(m.room, roomPlayer(t, m.room, "killer"), besideMine(60), besideMineY)
	placePlayer(m.room, roomPlayer(t, m.room, "third"), openX-(besideMine(60)-openX), besideMineY)
	dropArrowOf(t, m.room, "bomb", "killer", constants.ItemKindBomb, openX)

	deaths := make(map[string]int)
	for range 3 {
		maps.Copy(deaths, deathsInUpdate(tickUpdate(t, m.room, m.clock)))
	}
	if want := map[string]int{"killer": 1}; !maps.Equal(deaths, want) {
		t.Errorf("deaths = %v, want %v: the killer in its own blast, and not its teammate", deaths, want)
	}
	assertStats(t, m.room, "killer", PlayerStats{Deaths: 1, SelfKills: 1})
}

func TestTeams_FieldsOnlyWithTeams(t *testing.T) {
	t.Parallel()
	for _, teams := range []bool{false, true} {
		t.Run(fmt.Sprintf("teams %v", teams), func(t *testing.T) {
			t.Parallel()
			opts := []RoomOption{WithRounds(2)}
			if teams {
				opts = append(opts, WithTeams())
			}
			room, clock := newManualClockRoom(t, nil, opts...)
			m := &matchTest{t: t, room: room, clock: clock}
			m.tick(0)
			m.playRound(1)
			placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
			takeCloak(t, room, clock, "victim")

			// What the killer gets: the victim cloaked, which keeps its team
			seen := jsonOf(t, fullUpdate(room).For("killer"))
			states := seen["objectStates"].(map[string]any)
			if victim := states["victim"].(map[string]any); victim[constants.StateCloaked] != true {
				t.Fatalf("the victim is not cloaked: %v", victim)
			}
			for _, id := range []string{"killer", "victim"} {
				team, has := states[id].(map[string]any)[constants.StateTeam]
				if has != teams {
					t.Errorf("the state of %s has a team: %v (%v), want %v", id, has, team, teams)
				}
			}

			m.kill("killer", "victim")
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			match := jsonOf(t, fullUpdate(room))["match"].(map[string]any)
			if team, has := match["winnerTeam"]; has != teams || (teams && team != float64(team1)) {
				t.Errorf("match has winnerTeam %v: %v, want %v", team, has, teams)
			}
			for _, score := range match["scores"].([]any) {
				if _, has := score.(map[string]any)["team"]; has != teams {
					t.Errorf("score %v has a team: %v, want %v", score, has, teams)
				}
			}
			wantWinner := "killer"
			if teams {
				wantWinner = ""
			}
			if match["winnerId"] != wantWinner || match["winnerName"] != wantWinner {
				t.Errorf("winner %v named %v, want %q", match["winnerId"], match["winnerName"], wantWinner)
			}
		})
	}
}

// jsonOf returns what a client reads of an update.
func jsonOf(t *testing.T, update *types.GameUpdate) map[string]any {
	t.Helper()
	data, err := json.Marshal(update)
	if err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	return decoded
}

func TestTeams_Concurrent(t *testing.T) {
	t.Parallel()
	const workersPerKind, steps = 6, 150
	room, clock := newManualClockRoom(t, nil, WithRounds(3), WithTeams())
	var arrows atomic.Int64

	// totalWins counts the round wins of the match. The caller must hold simLock
	totalWins := func() int {
		total := 0
		for _, wins := range room.match.teamWins {
			total += wins
		}
		return total
	}
	// wonRound is the round of the match that last gained a win, or 0 if none has since the match
	// started. Only tick reads and writes it, under simLock
	wonRound := 0
	// tick applies one tick, and checks that it gave at most one round win, and none to a round
	// that has one already. Only ticks add wins: a leave ends a match without one
	tick := func() {
		room.simLock.Lock()
		defer room.simLock.Unlock()
		m := room.match
		before, roundBefore := totalWins(), m.round
		clock.Advance(5 * testTickInterval)
		applyEventLocked(room, roomTick(room))
		after := totalWins()
		switch {
		case after < before || m.round < roundBefore:
			// A new match
			wonRound = 0
		case after == before+1:
			if wonRound == m.round {
				t.Errorf("round %d was won twice", m.round)
			}
			wonRound = m.round
		case after > before+1:
			t.Errorf("one tick gave %d round wins", after-before)
		}
	}

	// check reads the match as one tick leaves it
	check := func() {
		room.simLock.Lock()
		defer room.simLock.Unlock()
		m := room.match
		total := 0
		for team, wins := range m.teamWins {
			if (team != team1 && team != team2) || wins > m.roundsToWin {
				t.Errorf("team %d has %d wins, of %d to win", team, wins, m.roundsToWin)
			}
			total += wins
		}
		if total > m.round {
			t.Errorf("%d round wins after %d rounds: a round gave more than one", total, m.round)
		}
		if len(m.wins) != 0 {
			t.Errorf("player wins %v with teams", m.wins)
		}
		if m.winnerTeam != game_objects.NoTeam && m.winnerID != "" {
			t.Errorf("both team %d and player %s won", m.winnerTeam, m.winnerID)
		}
		for _, player := range room.playerObjects() {
			if team := player.Team(); team != team1 && team != team2 {
				t.Errorf("%s has team %d", player.GetID(), team)
			}
		}
	}
	// shootSomeone puts an arrow of one player on another, which the next tick lets hit if they
	// are opponents
	shootSomeone := func(n int) {
		room.simLock.Lock()
		defer room.simLock.Unlock()
		players := room.playerObjects()
		if len(players) < 2 {
			return
		}
		victim, killer := players[n%len(players)], players[(n+1)%len(players)]
		x, y, _ := victim.Location()
		arrow := game_objects.NewArrowGameObject(fmt.Sprintf("arrow-%d", arrows.Add(1)), killer, x+100, y, 0.5, room.wrapPosition, room.Clock())
		arrow.SetState(constants.StateX, x)
		arrow.SetState(constants.StateY, y)
		room.addObject(arrow)
	}

	runConcurrently(4*workersPerKind, func(i int) {
		// Each joiner keeps one player in the room for a while, so that the room stays below its
		// limit
		lingering := ""
		defer func() {
			if lingering != "" {
				room.RemovePlayer(lingering)
			}
		}()
		for step := range steps {
			switch i % 4 {
			case 0:
				tick()
			case 1:
				id := fmt.Sprintf("joined-%d-%d", i, step)
				addPlayer(t, room, id)
				if step%10 == 0 {
					if lingering != "" {
						room.RemovePlayer(lingering)
					}
					lingering = id
				} else {
					room.RemovePlayer(id)
				}
			case 2:
				shootSomeone(i + step)
			case 3:
				check()
			}
		}
	})
	check()
	if got := len(room.playerObjects()); got != 2 {
		t.Errorf("%d players left, want the killer and the victim", got)
	}
	if !reflect.DeepEqual(room.match.wins, map[string]int{}) {
		t.Errorf("player wins = %v, want none", room.match.wins)
	}
}

// switchTeam makes a player ask to switch teams, and checks whether the room let it.
func (m *matchTest) switchTeam(id string, want bool) {
	m.t.Helper()
	if got := m.room.switchTeam(id); got != want {
		m.t.Errorf("switchTeam(%q) = %v, want %v", id, got, want)
	}
}

func TestTeams_SwitchTeam_OutsideRounds(t *testing.T) {
	t.Parallel()
	all := map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team2}
	tests := []struct {
		name string
		// roundsToWin is that of the match, 2 unless the row sets it
		roundsToWin int
		// reach brings the match to the phase in which the third asks to switch
		reach func(m *matchTest)
		want  bool
	}{
		{name: "in the countdown", reach: func(*matchTest) {}, want: true},
		{
			name: "after a round",
			reach: func(m *matchTest) {
				m.playRound(1)
				m.kill("third", "victim")
				m.kill("third", "fourth")
				m.assertPhase(types.MatchPhaseRoundOver, 1)
			},
			want: true,
		},
		{
			name:        "after the match",
			roundsToWin: 1,
			reach: func(m *matchTest) {
				m.playRound(1)
				m.kill("third", "victim")
				m.kill("third", "fourth")
				m.assertPhase(types.MatchPhaseMatchOver, 1)
			},
			want: true,
		},
		{
			name:        "while paused at the end of the match",
			roundsToWin: 1,
			reach: func(m *matchTest) {
				m.playRound(1)
				m.kill("third", "victim")
				m.kill("third", "fourth")
				m.assertPhase(types.MatchPhaseMatchOver, 1)
				m.room.setGameMaster("killer")
				if err := m.room.pauseMatch("killer"); err != nil {
					m.t.Fatalf("pause: %v", err)
				}
				m.assertPhase(types.MatchPhasePaused, 1)
			},
			want: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			roundsToWin := tt.roundsToWin
			if roundsToWin == 0 {
				roundsToWin = 2
			}
			m := newTeamCountdownTest(t, roundsToWin)
			tt.reach(m)
			m.switchTeam("third", tt.want)
			want := maps.Clone(all)
			if tt.want {
				// Free choice: three against one
				want["third"] = team2
			}
			m.assertTeams(want)
			// The scores tell the clients
			for _, score := range m.room.matchInfo().Scores {
				if score.PlayerID == "third" && score.Team != want["third"] {
					t.Errorf("the score of the third has team %d, want %d", score.Team, want["third"])
				}
			}
		})
	}
}

func TestTeams_SwitchTeam_KeepsBothTeams(t *testing.T) {
	t.Parallel()

	t.Run("the last of a team cannot switch in a match", func(t *testing.T) {
		t.Parallel()
		m := newTeamCountdownTest(t, 2)
		m.switchTeam("fourth", true)
		m.switchTeam("victim", false)
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team1})
		m.switchTeam("fourth", true) // and back
	})

	t.Run("while waiting anybody can switch, and a match starts with both teams", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithRounds(2), WithTeams())
		m := &matchTest{t: t, room: room, clock: clock}
		room.RemovePlayer("victim")
		m.assertPhase(types.MatchPhaseWaiting, 0)
		m.switchTeam("killer", true)
		m.assertTeams(map[string]int{"killer": team2})
		// The one who joins goes to the smaller team
		m.join("victim")
		m.assertTeams(map[string]int{"killer": team2, "victim": team1})
		m.tick(0)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertTeams(map[string]int{"killer": team2, "victim": team1})
	})

	t.Run("a chosen team sticks into the next match", func(t *testing.T) {
		t.Parallel()
		m := newTeamCountdownTest(t, 1)
		m.switchTeam("third", true)
		m.playRound(1)
		m.kill("third", "killer")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.tick(matchOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team2, "fourth": team2})
	})

	t.Run("no teams, no spectators", func(t *testing.T) {
		t.Parallel()
		m := newCountdownTest(t, 2)
		m.switchTeam("killer", false)
		team := newTeamCountdownTest(t, 2)
		spectator, err := AddPlayerToGame(team.room, "spectator", team.room.Password, true)
		if err != nil {
			t.Fatal(err)
		}
		team.switchTeam(spectator.ID, false)
		team.switchTeam("unknown", false)
	})
}

// assertQueuedTeams checks the switches that wait for the next round, as the scores tell them.
func (m *matchTest) assertQueuedTeams(want map[string]int) {
	m.t.Helper()
	got := make(map[string]int)
	for _, score := range m.room.matchInfo().Scores {
		if score.NextTeam != 0 {
			got[score.PlayerID] = score.NextTeam
		}
	}
	if !maps.Equal(got, want) {
		m.t.Errorf("queued teams = %v, want %v", got, want)
	}
}

func TestTeams_SwitchTeam_DuringRound(t *testing.T) {
	t.Parallel()
	all := map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team2}
	switched := map[string]int{"killer": team1, "victim": team2, "third": team2, "fourth": team2}
	queued := map[string]int{"third": team2}
	endRound := func(m *matchTest) {
		m.kill("killer", "victim")
		m.kill("killer", "fourth")
	}

	t.Run("it takes effect as the next round starts", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.switchTeam("third", true)
		m.assertTeams(all)
		m.assertQueuedTeams(queued)
		// The round is still won by the teams it began with
		endRound(m)
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.assertTeamWinner(team1)
		m.assertTeams(all)
		m.assertQueuedTeams(queued)
		m.tick(roundOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 2)
		m.assertTeams(switched)
		m.assertQueuedTeams(nil)
		m.assertTeamWins(map[int]int{team1: 1})
	})

	t.Run("a dead player can too, into the next match", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 1)
		m.kill("victim", "third")
		m.switchTeam("third", true)
		endRound(m)
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.assertTeams(all)
		m.tick(matchOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertTeams(switched)
	})

	for _, after := range []bool{false, true} {
		t.Run(fmt.Sprintf("a second switch takes it back, after the round: %v", after), func(t *testing.T) {
			t.Parallel()
			m := newTeamMatchTest(t, 2)
			m.switchTeam("third", true)
			if after {
				endRound(m)
				m.assertPhase(types.MatchPhaseRoundOver, 1)
			}
			m.switchTeam("third", true)
			m.assertQueuedTeams(nil)
			if !after {
				endRound(m)
			}
			m.tick(roundOverTime)
			m.assertPhase(types.MatchPhaseCountdown, 2)
			m.assertTeams(all)
		})
	}

	t.Run("the queue cannot empty a team, and players can trade places", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.switchTeam("third", true)
		m.switchTeam("killer", false)
		m.switchTeam("victim", true)
		m.switchTeam("killer", true)
		m.assertQueuedTeams(map[string]int{"killer": team2, "third": team2, "victim": team1})
		endRound(m)
		m.tick(roundOverTime)
		m.assertTeams(map[string]int{"killer": team2, "third": team2, "victim": team1, "fourth": team2})
	})

	t.Run("a leave that would let the queue empty a team keeps one player on it", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.switchTeam("third", true)
		m.room.RemovePlayer("killer")
		m.kill("third", "victim")
		m.kill("third", "fourth")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.tick(roundOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 2)
		m.assertTeams(map[string]int{"third": team1, "victim": team2, "fourth": team2})
		m.assertQueuedTeams(nil)
	})

	t.Run("of several whom a leave would let empty a team, the one that joined last stays", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.switchTeam("third", true)
		m.switchTeam("victim", true)
		m.switchTeam("killer", true)
		m.room.RemovePlayer("victim")
		m.assertQueuedTeams(map[string]int{"killer": team2, "third": team2})
		m.kill("killer", "fourth")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.tick(roundOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 2)
		m.assertTeams(map[string]int{"killer": team2, "third": team1, "fourth": team2})
	})

	t.Run("turning teams off drops it", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.room.setGameMaster("killer")
		m.switchTeam("third", true)
		mustChange(t, m.room, "killer", teamsTo(false))
		m.assertQueuedTeams(queued)
		endRound(m)
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.tick(roundOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertTeams(map[string]int{"killer": 0, "victim": 0, "third": 0, "fourth": 0})
		m.assertQueuedTeams(nil)
	})

	t.Run("a switch after the round that would empty a team until the next waits too", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.room.RemovePlayer("third")
		m.switchTeam("victim", true)
		endRound(m)
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		m.switchTeam("killer", true)
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "fourth": team2})
		m.tick(roundOverTime)
		m.assertPhase(types.MatchPhaseCountdown, 2)
		m.assertTeams(map[string]int{"killer": team2, "victim": team1, "fourth": team2})
	})

	t.Run("who joins goes to the smaller team of the next round", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 2)
		m.room.RemovePlayer("fourth")
		m.switchTeam("third", true)
		m.join("fifth")
		if got := roomPlayer(t, m.room, "fifth").Team(); got != team1 {
			t.Errorf("the fifth is on team %d, want %d", got, team1)
		}
	})
}

func TestTeams_FillEmptyTeam_AtMatchStart(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		// end ends the first match, from its countdown
		end  func(m *matchTest)
		want map[string]int
	}{
		{
			// The third joined last of team 1, which is all that is left
			name: "team 2 left",
			end: func(m *matchTest) {
				m.room.RemovePlayer("victim")
				m.room.RemovePlayer("fourth")
			},
			want: map[string]int{"killer": team1, "third": team2},
		},
		{
			// The fourth joined last of team 2, which is all that is left
			name: "team 1 left",
			end: func(m *matchTest) {
				m.room.RemovePlayer("killer")
				m.room.RemovePlayer("third")
			},
			want: map[string]int{"victim": team2, "fourth": team1},
		},
		{
			// Three against one, as chosen, stays so
			name: "three against one",
			end: func(m *matchTest) {
				m.switchTeam("fourth", true)
				m.playRound(1)
				m.kill("killer", "victim")
				m.assertPhase(types.MatchPhaseMatchOver, 1)
			},
			want: map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := newTeamCountdownTest(t, 1)
			tt.end(m)
			m.assertPhase(types.MatchPhaseMatchOver, 1)
			m.tick(matchOverTime)
			m.assertPhase(types.MatchPhaseCountdown, 1)
			m.assertTeams(tt.want)
		})
	}
}
