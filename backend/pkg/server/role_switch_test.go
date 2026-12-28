package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// setRole makes a person a spectator or a player, which must change its role.
func (m *matchTest) setRole(id string, isSpectator bool) {
	m.t.Helper()
	if !m.room.setSpectator(id, isSpectator) {
		m.t.Fatalf("setSpectator(%q, %v) changed nothing", id, isSpectator)
	}
}

// assertNoObject checks that a person has no player object.
func (m *matchTest) assertNoObject(id string) {
	m.t.Helper()
	if object, _ := m.room.ObjectManager.GetObject(id); object != nil {
		m.t.Errorf("%s has a player object, want none", id)
	}
}

// threeInPhase returns a match to roundsToWin between "killer", "victim" and "third", in phase.
// The killer won every round that is over.
func threeInPhase(t *testing.T, phase types.MatchPhase, roundsToWin int) *matchTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, WithRounds(roundsToWin), withWallClock(newWallClock().Now))
	room.setGameMaster("killer")
	m := &matchTest{t: t, room: room, clock: clock}
	m.join("third")
	if phase == types.MatchPhaseWaiting {
		return m
	}
	m.tick(0)
	if phase == types.MatchPhaseCountdown {
		return m
	}
	m.playRound(1)
	if phase == types.MatchPhasePlaying {
		return m
	}
	m.kill("killer", "victim")
	m.kill("killer", "third")
	if phase == types.MatchPhasePaused {
		if err := room.pauseMatch("killer"); err != nil {
			t.Fatalf("pausing at the end of the match: %v", err)
		}
	}
	m.assertPhase(phase, 1)
	return m
}

// no e2e because it needs an exact clock for every phase; spectate.spec.js shows a match that a
// switch ends.
func TestSetSpectator_Match(t *testing.T) {
	t.Parallel()
	t.Run("the match goes on between the two others", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			phase             types.MatchPhase
			roundsToWin       int
			round, killerWins int
			victimDead        bool
		}{
			{phase: types.MatchPhaseWaiting, roundsToWin: 3},
			{phase: types.MatchPhaseCountdown, roundsToWin: 3, round: 1},
			{phase: types.MatchPhasePlaying, roundsToWin: 3, round: 1},
			{phase: types.MatchPhaseRoundOver, roundsToWin: 3, round: 1, killerWins: 1, victimDead: true},
			{phase: types.MatchPhaseMatchOver, roundsToWin: 1, round: 1, killerWins: 1, victimDead: true},
			{phase: types.MatchPhasePaused, roundsToWin: 1, round: 1, killerWins: 1, victimDead: true},
		}
		for _, tt := range tests {
			t.Run(string(tt.phase), func(t *testing.T) {
				t.Parallel()
				m := threeInPhase(t, tt.phase, tt.roundsToWin)

				m.setRole("third", true)
				m.assertPhase(tt.phase, tt.round)
				m.tick(0)
				if tt.phase == types.MatchPhaseWaiting {
					// The two others are enough for the match to start
					m.assertPhase(types.MatchPhaseCountdown, 1)
				} else {
					m.assertPhase(tt.phase, tt.round)
				}
				m.assertNoObject("third")
				m.assertScores(
					types.MatchScore{PlayerID: "killer", Name: "killer", Wins: tt.killerWins},
					types.MatchScore{PlayerID: "victim", Name: "victim"},
				)
				m.assertDead("killer", false)
				m.assertDead("victim", tt.victimDead)
				if tt.phase == types.MatchPhasePlaying {
					// The round ends when one of the two is left
					m.kill("killer", "victim")
					m.assertPhase(types.MatchPhaseRoundOver, 1)
					m.assertWinner("killer")
				}
			})
		}
	})

	for _, phase := range []types.MatchPhase{types.MatchPhaseCountdown, types.MatchPhasePlaying} {
		t.Run("the last opponent switches in "+string(phase), func(t *testing.T) {
			t.Parallel()
			m := matchInPhase(t, phase)
			m.setRole("victim", true)
			m.assertPhase(types.MatchPhaseMatchOver, 1)
			m.assertWinner("killer")
		})
		t.Run("the last player of a team switches in "+string(phase), func(t *testing.T) {
			t.Parallel()
			m := newTeamCountdownTest(t, 3)
			if phase == types.MatchPhasePlaying {
				m.playRound(1)
			}
			m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team2})
			m.setRole("victim", true)
			m.assertPhase(phase, 1)
			m.setRole("fourth", true)
			m.assertPhase(types.MatchPhaseMatchOver, 1)
			m.assertTeamWinner(team1)
			m.assertTeams(map[string]int{"killer": team1, "third": team1})
		})
	}
}

// no e2e because it takes 16 people and a dead player's vote.
func TestSetSpectator_KeepsPlaceDropsVote(t *testing.T) {
	t.Parallel()
	t.Run("who spectates counts among the 16", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		created, room := st.create(freePlayRequest)
		fillRoom(t, st.server, created)
		join := func() int {
			return doJSON(t, st.server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
				PlayerName: "late", RoomCode: created.RoomCode, RoomPassword: created.RoomPassword,
			}, nil).Code
		}
		if !room.setSpectator(created.PlayerID, true) {
			t.Fatal("the switch to spectator changed nothing")
		}
		if got := room.GetNumberOfConnectedPlayers(); got != MaxRoomPlayers {
			t.Errorf("%d people in the room, want %d", got, MaxRoomPlayers)
		}
		if err := room.AddPlayer("late", &ConnectedPlayer{ID: "late", Name: "late"}); !errors.Is(err, errRoomFull) {
			t.Errorf("a join after the switch: %v, want %v", err, errRoomFull)
		}
		if status := join(); status != http.StatusConflict {
			t.Errorf("a join after the switch: status %d, want 409", status)
		}
		// Its own way back is no join
		if !room.setSpectator(created.PlayerID, false) {
			t.Error("in a full room the spectator cannot play again")
		}
	})

	t.Run("its item vote does not count", func(t *testing.T) {
		t.Parallel()
		v := newVoteTest(t)
		candidates := v.candidates()
		v.vote("ghost1", candidates[0])
		if votes := v.room.itemDrops.votes; len(votes) != 1 {
			t.Fatalf("votes %v, want that of ghost1", votes)
		}
		v.setRole("ghost1", true)
		if votes := v.room.itemDrops.votes; len(votes) != 0 {
			t.Errorf("votes %v after the switch, want none", votes)
		}
		if v.room.castItemVote("ghost1", candidates[0]) {
			t.Error("a spectator voted")
		}
	})
}

func TestSetSpectator_BackToPlayer(t *testing.T) {
	t.Parallel()
	t.Run("free play", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		m := &matchTest{t: t, room: room, clock: clock}
		m.kill("victim", "killer")
		m.tick(constants.PlayerRespawnTimeSec * time.Second)
		m.kill("killer", "victim")
		assertStats(t, room, "killer", PlayerStats{Kills: 1, Deaths: 1})
		pressKey(room, "killer", "D")

		m.setRole("killer", true)
		m.assertNoObject("killer")
		if stats, exists := room.GetPlayerStats("killer"); exists {
			t.Errorf("a spectator has stats %+v", stats)
		}
		m.setRole("killer", false)
		assertStats(t, room, "killer", PlayerStats{})
		m.assertDead("killer", true)
		m.tick(constants.PlayerRespawnTimeSec*time.Second - time.Millisecond)
		m.assertDead("killer", true)
		m.tick(time.Millisecond)
		m.assertDead("killer", false)
		// The spawn is no death, and the key held before the switch moves nobody
		assertStats(t, room, "killer", PlayerStats{})
		m.tick(testTickInterval)
		if dx := stateNumber(t, roomPlayer(t, room, "killer"), constants.StateDx); dx != 0 {
			t.Errorf("dx = %v after the spawn, want 0 with no key held", dx)
		}
	})

	for _, tt := range []struct {
		phase       types.MatchPhase
		roundsToWin int
		// round is the round in which the player lives again
		round int
	}{
		{types.MatchPhaseCountdown, 3, 2},
		{types.MatchPhasePlaying, 3, 2},
		{types.MatchPhaseRoundOver, 3, 2},
		{types.MatchPhaseMatchOver, 1, 1},
	} {
		t.Run("match in "+string(tt.phase), func(t *testing.T) {
			t.Parallel()
			m := threeInPhase(t, tt.phase, tt.roundsToWin)
			// The switch is of the player who has the wins and the kills
			m.setRole("killer", true)
			m.setRole("killer", false)
			m.assertPhase(tt.phase, 1)
			m.assertDead("killer", true)
			assertStats(t, m.room, "killer", PlayerStats{})
			if wins := m.room.match.wins["killer"]; wins != 0 {
				t.Errorf("%d wins, want 0", wins)
			}

			if tt.phase == types.MatchPhaseCountdown {
				m.playRound(1)
				m.assertDead("killer", true)
			}
			if m.room.match.phase == types.MatchPhasePlaying {
				// The dead do not count for the round, nor respawn in it
				m.tick(constants.PlayerRespawnTimeSec * time.Second)
				m.assertDead("killer", true)
				m.kill("victim", "third")
				m.assertPhase(types.MatchPhaseRoundOver, 1)
			}
			m.assertDead("killer", true)
			m.tick(matchOverTime)
			m.assertPhase(types.MatchPhaseCountdown, tt.round)
			m.assertDead("killer", false)
		})
	}

	t.Run("match that waits for players", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting)
		m.setRole("killer", true)
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhaseWaiting, 0)
		m.setRole("killer", false)
		m.assertDead("killer", false)
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhaseCountdown, 1)
	})

	t.Run("teams", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 3)
		m.kill("killer", "victim")
		m.kill("killer", "fourth")
		m.assertTeamWins(map[int]int{team1: 1})
		m.join("fifth")
		m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "fourth": team2, "fifth": team1})
		m.setRole("victim", true)
		m.setRole("killer", true)
		// Two are left on team 1 and one on team 2, where the killer comes back
		m.setRole("killer", false)
		m.assertTeams(map[string]int{"killer": team2, "third": team1, "fourth": team2, "fifth": team1})
		m.setRole("fourth", true)
		m.setRole("third", true)
		m.setRole("fifth", true)
		m.setRole("third", false)
		m.assertTeams(map[string]int{"killer": team2, "third": team1})
	})

	t.Run("teams, with the wins of the team", func(t *testing.T) {
		t.Parallel()
		m := newTeamMatchTest(t, 3)
		m.kill("killer", "victim")
		m.kill("killer", "fourth")
		m.setRole("victim", true)
		m.setRole("killer", true)
		m.setRole("fourth", true)
		// With team 2 empty the match is over, and team 1 has won it
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.setRole("killer", false)
		m.assertTeams(map[string]int{"third": team1, "killer": team2})
		m.setRole("victim", false)
		m.setRole("third", true)
		m.setRole("third", false)
		m.assertTeams(map[string]int{"killer": team2, "victim": team1, "third": team1})
		m.assertTeamWins(map[int]int{team1: 1})
		wins := make(map[string]int)
		for _, score := range m.room.matchInfo().Scores {
			wins[score.PlayerID] = score.Wins
		}
		if want := map[string]int{"killer": 0, "victim": 1, "third": 1}; !maps.Equal(wins, want) {
			t.Errorf("wins %v, want those of the teams, %v", wins, want)
		}
	})
}

// roleRequest is a SetSpectator payload.
func roleRequest(isSpectator bool) types.SetSpectatorRequest {
	return types.SetSpectatorRequest{IsSpectator: &isSpectator}
}

// A message that changes nothing queues no update and no list of spectators. One that switches, the
// control, queues one of each. The server runs no workers, so what it would send stays in its queues.
func TestSetSpectator_Dropped(t *testing.T) {
	t.Parallel()
	training := &TrainingOptions{Enabled: true}
	stepped := []RoomOption{AsStepped()}
	tests := []struct {
		name     string
		training *TrainingOptions
		opts     []RoomOption
		// spectates makes the sender a spectator who joined as one, isBot a bot player
		spectates, isBot bool
		payload          any
		// switches is whether the message changes the role, which queues one of each update
		switches bool
	}{
		{name: "a player without a role", payload: map[string]any{}},
		{name: "a spectator without a role", spectates: true, payload: map[string]any{}},
		{name: "a player with null as the role", payload: map[string]any{"isSpectator": nil}},
		{name: "a spectator with null as the role", spectates: true, payload: map[string]any{"isSpectator": nil}},
		{name: "no boolean as the role", payload: map[string]any{"isSpectator": "true"}},
		{name: "a bot player", isBot: true, payload: roleRequest(true)},
		{name: "a player who plays", payload: roleRequest(false)},
		{name: "a spectator who spectates", spectates: true, payload: roleRequest(true)},
		{name: "a player of a training room", training: training, payload: roleRequest(true)},
		{name: "a spectator of a training room", training: training, spectates: true, payload: roleRequest(false)},
		{name: "a player of a stepped room", training: training, opts: stepped, payload: roleRequest(true)},
		{name: "a spectator of a stepped room", training: training, opts: stepped, spectates: true, payload: roleRequest(false)},
		{name: "a player who switches", payload: roleRequest(true), switches: true},
		{name: "a spectator who switches", spectates: true, payload: roleRequest(false), switches: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, err := NewGameRoomWithTrainingConfig("room-id", "room", "PASSWORD", "ABCD", "testdata/flat.json", nil, tt.training, tt.opts...)
			if err != nil {
				t.Fatal(err)
			}
			addPlayer(t, room, "other")
			sender := &ConnectedPlayer{ID: "sender", Name: "sender", Token: "sender-token", IsSpectator: tt.spectates, IsBot: tt.isBot}
			if err := room.AddPlayer(sender.ID, sender); err != nil {
				t.Fatal(err)
			}
			s := newQuietServer()
			s.roomManager.AddGameRoom(room)
			httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
			t.Cleanup(httpServer.Close)

			client := connectPlayer(t, httpServer.URL, room, sender)
			// The server handles the messages of a connection in order, and a refused rejoin queues
			// nothing, so once its answer comes the server is done with those before
			waitForServer := func() {
				t.Helper()
				if client.rejoin(room, &ConnectedPlayer{ID: sender.ID, Token: "wrong"}).Success {
					t.Fatal("a rejoin with a wrong token succeeded")
				}
			}
			waitForServer()
			drain(s.gameStateUpdateQueue)
			drain(s.spectatorUpdateQueue)

			client.send("SetSpectator", tt.payload)
			waitForServer()
			assertRole(t, room, sender.ID, tt.spectates != tt.switches)
			want := 0
			if tt.switches {
				want = 1
			}
			if updates, lists := drain(s.gameStateUpdateQueue), drain(s.spectatorUpdateQueue); updates != want || lists != want {
				t.Errorf("%d game updates and %d lists of spectators queued, want %d of each", updates, lists, want)
			}
		})
	}
}

// drain empties a queue and returns how many items it had.
func drain[T any](queue chan T) int {
	for n := 0; ; n++ {
		select {
		case <-queue:
		default:
			return n
		}
	}
}

// assertRole checks that a person is a spectator without a player object, or a player with one.
func assertRole(t *testing.T, room *GameRoom, id string, isSpectator bool) {
	t.Helper()
	room.simLock.Lock()
	defer room.simLock.Unlock()
	object, _ := room.ObjectManager.GetObject(id)
	if got := room.isSpectator(id); got != isSpectator || (object == nil) != isSpectator {
		t.Errorf("%s spectates = %v and has an object = %v, want spectates = %v", id, got, object != nil, isSpectator)
	}
}

// A switch sends every client a full update without or with the player, and the new list.
func TestSetSpectator_SendsUpdates(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	bob := joinRoom(t, st.server, created, "bob", false)
	st.take()
	alice := st.connect(room, created.PlayerID, created.PlayerToken)
	bobClient := st.connect(room, bob.PlayerID, bob.PlayerToken)
	holdsAlice := func(want bool) func(types.GameUpdate) bool {
		return func(update types.GameUpdate) bool {
			_, held := update.ObjectStates[created.PlayerID]
			return held == want
		}
	}

	alice.send("SetSpectator", roleRequest(true))
	for _, client := range []*playerClient{alice, bobClient} {
		client.fullUpdateWhere(5*time.Second, holdsAlice(false))
	}
	assertRole(t, room, created.PlayerID, true)
	// The connection stays, and the way back works on it
	alice.send("SetSpectator", roleRequest(false))
	for _, client := range []*playerClient{alice, bobClient} {
		client.fullUpdateWhere(5*time.Second, holdsAlice(true))
	}
	assertRole(t, room, created.PlayerID, false)

	alice.send("SetSpectator", roleRequest(true))
	bobClient.spectatorsUntil("first")
	alice.send("SetSpectator", roleRequest(false))
	bobClient.spectatorsUntil()
	// The game master has kept its role, and nobody has joined or left
	if got := room.GameMasterID(); got != created.PlayerID {
		t.Errorf("game master %q, want %q", got, created.PlayerID)
	}
	st.assertEvents(t)
}

func TestSetSpectator_GameMasterKeepsRights(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 3})
	second := joinRoom(t, st.server, created, "second", false)
	third := joinRoom(t, st.server, created, "third", false)
	client := st.connect(room, created.PlayerID, created.PlayerToken)
	st.connect(room, second.PlayerID, second.PlayerToken)
	st.connect(room, third.PlayerID, third.PlayerToken)
	path := "/api/rooms/" + room.ID
	post := func(action string) {
		t.Helper()
		if status, message := st.doRaw(http.MethodPost, path+"/"+action, created.PlayerToken, nil); status != http.StatusOK {
			t.Fatalf("%s: status %d with error %q, want 200", action, status, message)
		}
	}
	phase := func() types.MatchPhase {
		room.simLock.Lock()
		defer room.simLock.Unlock()
		return room.match.phase
	}
	endMatch := func() {
		room.simLock.Lock()
		defer room.simLock.Unlock()
		room.match.enter(types.MatchPhaseMatchOver, room.clock.Now())
	}
	switchTo := func(isSpectator bool) {
		t.Helper()
		client.send("SetSpectator", roleRequest(isSpectator))
		waitUntil(t, "the role has changed", func() bool { return room.isSpectator(created.PlayerID) == isSpectator })
	}

	// A pause that is held stays at both switches
	endMatch()
	post("pause")
	for _, isSpectator := range []bool{true, false, true} {
		switchTo(isSpectator)
		if got := phase(); got != types.MatchPhasePaused {
			t.Fatalf("phase %s after the switch, want paused", got)
		}
		if got := room.GameMasterID(); got != created.PlayerID {
			t.Fatalf("game master %q after the switch, want %q", got, created.PlayerID)
		}
	}

	// As a spectator it changes the settings, and resumes and pauses
	settings := roomSettings(room)
	settings.RoundsToWin = 5
	body, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}
	if status, message := st.doRaw(http.MethodPut, path+"/settings", created.PlayerToken, body); status != http.StatusOK {
		t.Fatalf("settings: status %d with error %q, want 200", status, message)
	}
	if got := roomSettings(room).RoundsToWin; got != 5 {
		t.Errorf("rounds to win %d, want 5", got)
	}
	post("resume")
	if got := phase(); got == types.MatchPhasePaused {
		t.Error("the match is still paused after the resume")
	}
	endMatch()
	post("pause")
	if got := phase(); got != types.MatchPhasePaused {
		t.Errorf("phase %s after the pause, want paused", got)
	}
}

// Switches race ticks that start rounds, joins, exits and the updates sent to connections. Run
// under the race detector (task be:test:race).
func TestSetSpectator_Concurrent(t *testing.T) {
	t.Parallel()
	for run := range 5 {
		st := newSIEMTest(t)
		opts := []RoomOption{WithRounds(2), WithItemDrops(), withWallClock(newWallClock().Now)}
		if run%2 == 1 {
			opts = append(opts, WithTeams())
		}
		room, clock := newManualClockRoom(t, nil, opts...)
		room.setGameMaster("killer")
		st.server.roomManager.AddGameRoom(room)
		for _, id := range []string{"killer", "victim"} {
			client := connectPlayer(t, st.http.URL+"/ws", room, &ConnectedPlayer{ID: id, Token: id + "-token"})
			// Read everything, so that no write waits
			go func() {
				for {
					if _, _, err := client.ws.ReadMessage(); err != nil {
						return
					}
				}
			}()
		}
		const leavers = 5
		leaverID := func(i int) string { return fmt.Sprintf("leaver-%d", i) }
		for i := range leavers {
			addPlayer(t, room, leaverID(i))
		}

		runConcurrently(8, func(i int) {
			switch i {
			case 0:
				// Each tick moves on half a second, so rounds end and new ones start
				for range 300 {
					clock.Advance(500 * time.Millisecond)
					applyEvent(room, roomTick(room))
				}
			case 1:
				for j := range 60 {
					id := fmt.Sprintf("joined-%d", j)
					addPlayer(t, room, id)
					room.setSpectator(id, true)
					room.RemovePlayer(id)
				}
			case 2:
				// The exits race the switches of the same people
				for j := range leavers {
					time.Sleep(time.Millisecond)
					room.RemovePlayer(leaverID(j))
				}
			case 3:
				for range 100 {
					if err := st.server.sendGameUpdate(GameUpdateQueueItem{RoomID: room.ID, Update: &types.GameUpdate{FullUpdate: true}}); err != nil {
						t.Errorf("sending an update: %v", err)
					}
					st.server.spectatorUpdateQueue <- SpectatorUpdateQueueItem{RoomID: room.ID}
				}
			case 4:
				for j := range 1000 {
					room.setSpectator(leaverID(j%leavers), j/leavers%2 == 0)
				}
			default:
				// Several workers switch the same two
				for j := range 300 {
					room.setSpectator([]string{"killer", "victim"}[j%2], (i+j/2)%2 == 0)
				}
			}
		})

		assertRolesMatchObjects(t, room)
		if got := room.GetNumberOfConnectedPlayers(); got != 2 {
			t.Errorf("%d people in the room, want the killer and the victim", got)
		}
	}
}

// assertRolesMatchObjects checks that the room has one player object and stats for each player,
// and none for a spectator or for somebody who has left.
func assertRolesMatchObjects(t *testing.T, room *GameRoom) {
	t.Helper()
	room.simLock.Lock()
	defer room.simLock.Unlock()
	var objects, players []string
	for _, object := range room.playerObjects() {
		objects = append(objects, object.GetID())
	}
	room.LockObject.Lock()
	defer room.LockObject.Unlock()
	for id, player := range room.Players {
		_, hasStats := room.PlayerStats[id]
		if hasStats == player.IsSpectator {
			t.Errorf("%s spectates = %v and has stats = %v", id, player.IsSpectator, hasStats)
		}
		if !player.IsSpectator {
			players = append(players, id)
			if room.match != nil && room.match.teams {
				object, _ := room.ObjectManager.GetObject(id)
				if team := object.(*game_objects.PlayerGameObject).Team(); team != team1 && team != team2 {
					t.Errorf("%s has team %d", id, team)
				}
			}
		}
	}
	slices.Sort(objects)
	slices.Sort(players)
	if !slices.Equal(objects, players) {
		t.Errorf("player objects of %v, want those of the players %v", objects, players)
	}
}
