package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// newQuietServer returns a server that runs none of its workers: the updates it queues stay in
// its queue, so that a test can count them.
func newQuietServer() *Server {
	return &Server{
		gameStateUpdateQueue: make(chan GameUpdateQueueItem, 100),
		spectatorUpdateQueue: make(chan SpectatorUpdateQueueItem, 100),
		connectionsByRoom:    make(map[string]map[string]*Connection),
		lastActivity:         make(map[string]time.Time),
		lastPersonConnected:  make(map[string]time.Time),
		roomManager:          NewRoomManager(),
	}
}

// newRoomWithID is newManualClockRoom for a room with the ID given, so that a server can hold
// several of them.
func newRoomWithID(t *testing.T, id string, opts ...RoomOption) (*GameRoom, *simclock.ManualClock) {
	t.Helper()
	clock := simclock.NewManualClock()
	room, err := NewGameRoomWithTrainingConfig(id, "room", "PASSWORD", "ABCD", "testdata/flat.json", nil, nil, append([]RoomOption{WithClock(clock)}, opts...)...)
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}
	for _, id := range []string{"killer", "victim"} {
		addPlayer(t, room, id)
	}
	room.setGameMaster("killer")
	return room, clock
}

// addBotPlayer adds a bot player with the given ID to the room.
func addBotPlayer(t *testing.T, room *GameRoom, id string) {
	t.Helper()
	if err := room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id + "-token", IsBot: true}); err != nil {
		t.Fatalf("AddPlayer(%q) = %v, want no error", id, err)
	}
}

// putTeam asks the server, with the token given, to put a player of a room on team, and returns
// the status and the error of the answer.
func putTeam(t *testing.T, s *Server, roomID, playerID, token string, team int) (int, string) {
	t.Helper()
	return putTeamBody(t, s, roomID, playerID, token, fmt.Sprintf(`{"team": %d}`, team))
}

// putTeamBody is putTeam with a raw body.
func putTeamBody(t *testing.T, s *Server, roomID, playerID, token, body string) (int, string) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPut, "/api/rooms/"+roomID+"/players/"+playerID+"/team", strings.NewReader(body))
	if token != "" {
		req.Header.Set("X-Player-Token", token)
	}
	rr := httptest.NewRecorder()
	s.routeRoomRequest(rr, req)
	var response RoomActionHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		t.Fatalf("PUT team: status %d, body %s", rr.Code, rr.Body.String())
	}
	if response.Success != (rr.Code == http.StatusOK) {
		t.Errorf("PUT team: status %d with success %v", rr.Code, response.Success)
	}
	return rr.Code, response.Error
}

// teamsOf returns the team of each player of the room.
func teamsOf(room *GameRoom) map[string]int {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	teams := make(map[string]int)
	for _, player := range room.playerObjects() {
		teams[player.GetID()] = player.Team()
	}
	return teams
}

// assertFullUpdateTeams checks that a full update of the room carries the teams in the players'
// states and in the scores.
func assertFullUpdateTeams(t *testing.T, room *GameRoom, want map[string]int) {
	t.Helper()
	update := fullUpdate(room)
	for id, team := range want {
		if got := fmt.Sprint(update.ObjectStates[id][constants.StateTeam]); got != fmt.Sprint(team) {
			t.Errorf("the state of %s has team %s, want %d", id, got, team)
		}
	}
	for _, score := range update.Match.Scores {
		if score.Team != want[score.PlayerID] {
			t.Errorf("the score of %s has team %d, want %d", score.PlayerID, score.Team, want[score.PlayerID])
		}
	}
}

// teamMatchInPhase returns a match room with teams whose game master is the killer, held by a
// quiet server, in phase. The killer and the third, a person, play the victim and the robot, a
// bot player. Team 1 has won every round so far. A match that is over or paused was of one round,
// every other of 3.
func teamMatchInPhase(t *testing.T, phase types.MatchPhase) (*matchTest, *Server) {
	t.Helper()
	roundsToWin := 3
	if phase == types.MatchPhaseMatchOver || phase == types.MatchPhasePaused {
		roundsToWin = 1
	}
	room, clock := newRoomWithID(t, "room-id", WithRounds(roundsToWin), WithTeams(), withWallClock(newWallClock().Now))
	m := &matchTest{t: t, room: room, clock: clock}
	m.join("third")
	addBotPlayer(t, room, "robot")
	m.assertTeams(map[string]int{"killer": team1, "victim": team2, "third": team1, "robot": team2})
	s := newQuietServer()
	s.roomManager.AddGameRoom(room)
	if phase == types.MatchPhaseWaiting {
		return m, s
	}
	m.tick(0)
	if phase == types.MatchPhaseCountdown {
		return m, s
	}
	m.playRound(1)
	if phase == types.MatchPhasePlaying {
		return m, s
	}
	m.kill("killer", "victim")
	m.kill("killer", "robot")
	if phase == types.MatchPhaseRoundOver {
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		return m, s
	}
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	if phase == types.MatchPhasePaused {
		if err := room.pauseMatch("killer"); err != nil {
			t.Fatalf("pausing at the end of the match: %v", err)
		}
		m.assertPhase(types.MatchPhasePaused, 1)
	}
	return m, s
}

func TestMovePlayerTeam_Phases(t *testing.T) {
	t.Parallel()
	before := map[string]int{"killer": team1, "victim": team2, "third": team1, "robot": team2}
	moved := map[string]int{"killer": team1, "victim": team2, "third": team2, "robot": team1}
	tests := []struct {
		phase types.MatchPhase
		want  map[string]int
		// queued are the moves that wait for the next round
		queued map[string]int
	}{
		{phase: types.MatchPhaseWaiting, want: moved},
		{phase: types.MatchPhaseCountdown, want: moved},
		{phase: types.MatchPhasePlaying, want: before, queued: map[string]int{"third": team2, "robot": team1}},
		{phase: types.MatchPhaseRoundOver, want: moved},
		{phase: types.MatchPhaseMatchOver, want: moved},
		{phase: types.MatchPhasePaused, want: moved},
	}
	for _, tt := range tests {
		t.Run(string(tt.phase), func(t *testing.T) {
			t.Parallel()
			m, s := teamMatchInPhase(t, tt.phase)
			// A person, then a bot
			for _, move := range []struct {
				id   string
				team int
			}{{"third", team2}, {"robot", team1}} {
				if status, message := putTeam(t, s, m.room.ID, move.id, "killer-token", move.team); status != http.StatusOK {
					t.Errorf("moving %s: status %d with error %q, want 200", move.id, status, message)
				}
			}
			m.assertTeams(tt.want)
			m.assertQueuedTeams(tt.queued)
			if got := len(s.gameStateUpdateQueue); got != 2 {
				t.Errorf("%d updates queued, want 2", got)
			}
			assertFullUpdateTeams(t, m.room, tt.want)
			m.assertPhase(tt.phase, m.room.match.round)
		})
	}
}

func TestMovePlayerTeam_LastOfTeam(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		phase   types.MatchPhase
		player  string
		team    int
		status  int
		err     string
		want    map[string]int
		updates int
	}{
		{
			name: "the last of a team in the countdown", phase: types.MatchPhaseCountdown, player: "victim", team: team1,
			status: http.StatusConflict, err: string(errTeamLeftEmpty), want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "the last of a team while a round is played", phase: types.MatchPhasePlaying, player: "victim", team: team1,
			status: http.StatusConflict, err: string(errTeamLeftEmpty), want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "the last of a team after a round", phase: types.MatchPhaseRoundOver, player: "killer", team: team2,
			status: http.StatusConflict, err: string(errTeamLeftEmpty), want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "the last of a team after the match", phase: types.MatchPhaseMatchOver, player: "victim", team: team1,
			status: http.StatusConflict, err: string(errTeamLeftEmpty), want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "the last of a team while paused", phase: types.MatchPhasePaused, player: "killer", team: team2,
			status: http.StatusConflict, err: string(errTeamLeftEmpty), want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "the last of a team while waiting", phase: types.MatchPhaseWaiting, player: "victim", team: team1,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team1}, updates: 1,
		},
		{
			name: "to its own team, the last of it, in the countdown", phase: types.MatchPhaseCountdown, player: "victim", team: team2,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "to its own team while a round is played", phase: types.MatchPhasePlaying, player: "killer", team: team1,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "to its own team, the last of it, while waiting", phase: types.MatchPhaseWaiting, player: "killer", team: team1,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "to its own team, the last of it, after a round", phase: types.MatchPhaseRoundOver, player: "victim", team: team2,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "to its own team, the last of it, after the match", phase: types.MatchPhaseMatchOver, player: "killer", team: team1,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team2},
		},
		{
			name: "to its own team, the last of it, while paused", phase: types.MatchPhasePaused, player: "victim", team: team2,
			status: http.StatusOK, want: map[string]int{"killer": team1, "victim": team2},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			roundsToWin := 3
			if tt.phase == types.MatchPhaseMatchOver || tt.phase == types.MatchPhasePaused {
				roundsToWin = 1
			}
			room, clock := newRoomWithID(t, "room-id", WithRounds(roundsToWin), WithTeams(), withWallClock(newWallClock().Now))
			m := &matchTest{t: t, room: room, clock: clock}
			s := newQuietServer()
			s.roomManager.AddGameRoom(room)
			switch tt.phase {
			case types.MatchPhaseCountdown:
				m.tick(0)
			case types.MatchPhasePlaying:
				m.tick(0)
				m.playRound(1)
			case types.MatchPhaseRoundOver, types.MatchPhaseMatchOver, types.MatchPhasePaused:
				m.tick(0)
				m.playRound(1)
				m.kill("killer", "victim")
				if tt.phase == types.MatchPhasePaused {
					m.assertPhase(types.MatchPhaseMatchOver, 1)
					if err := room.pauseMatch("killer"); err != nil {
						t.Fatal(err)
					}
				}
			}
			m.assertPhase(tt.phase, room.match.round)

			if status, message := putTeam(t, s, room.ID, tt.player, "killer-token", tt.team); status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			m.assertTeams(tt.want)
			if got := len(s.gameStateUpdateQueue); got != tt.updates {
				t.Errorf("%d updates queued, want %d", got, tt.updates)
			}
		})
	}
}

func TestHandleMovePlayerTeam(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	room, _ := newRoomWithID(t, "teams-room", WithRounds(3), WithTeams())
	if err := room.AddPlayer("spectator", &ConnectedPlayer{ID: "spectator", Name: "spectator", Token: "spectator-token", IsSpectator: true}); err != nil {
		t.Fatal(err)
	}
	freeRoom, _ := newRoomWithID(t, "free-room")
	matchRoom, _ := newRoomWithID(t, "match-room", WithRounds(3))
	for _, r := range []*GameRoom{room, freeRoom, matchRoom} {
		st.server.roomManager.AddGameRoom(r)
		t.Cleanup(func() { st.server.roomManager.RemoveGameRoom(r.ID) })
	}
	st.take()
	initial := map[string]int{"killer": team1, "victim": team2}

	const missing = "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)"
	valid := `{"team": 1}`
	tooLarge := `{"team": 1, "pad": "` + strings.Repeat("a", maxSettingsBodyBytes) + `"}`
	for _, tt := range []struct {
		name   string
		roomID string
		player string
		token  string
		body   string
		status int
		err    string
		want   []siemEvent
	}{
		{"no token", room.ID, "victim", "", valid, 401, missing, []siemEvent{deniedEvent(deniedSetTeam, deniedMissingToken, room)}},
		{"no token, an invalid body", room.ID, "victim", "", `{"team": 3}`, 401, missing, []siemEvent{deniedEvent(deniedSetTeam, deniedMissingToken, room)}},
		{"a token of nobody in the room", room.ID, "victim", "wrong", valid, 403, "Player token is not authorized for this room", []siemEvent{deniedEvent(deniedSetTeam, deniedInvalidToken, room)}},
		{"a token of nobody in the room, no JSON", room.ID, "victim", "wrong", "team 1", 403, "Player token is not authorized for this room", []siemEvent{deniedEvent(deniedSetTeam, deniedInvalidToken, room)}},
		{"another player", room.ID, "victim", "victim-token", valid, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedSetTeam, deniedNotGameMaster, room)}},
		{"another player, an invalid body", room.ID, "victim", "victim-token", `{"team": 0}`, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedSetTeam, deniedNotGameMaster, room)}},
		{"a spectator", room.ID, "victim", "spectator-token", valid, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedSetTeam, deniedNotGameMaster, room)}},
		{"a body over 1 MiB", room.ID, "victim", "killer-token", tooLarge, 400, "Invalid request format", nil},
		{"no JSON", room.ID, "victim", "killer-token", "team 1", 400, "Invalid request format", nil},
		{"team 0", room.ID, "victim", "killer-token", `{"team": 0}`, 400, "team must be 1 or 2", nil},
		{"team 3", room.ID, "victim", "killer-token", `{"team": 3}`, 400, "team must be 1 or 2", nil},
		{"no team", room.ID, "victim", "killer-token", `{}`, 400, "team must be 1 or 2", nil},
		{"an unknown room", "no-such-room", "victim", "killer-token", valid, 404, "Room not found", nil},
		{"an unknown player", room.ID, "nobody", "killer-token", valid, 404, "Player not found", nil},
		{"a spectator moved", room.ID, "spectator", "killer-token", valid, 400, "A spectator has no team", nil},
		{"a room in free play", freeRoom.ID, "victim", "killer-token", valid, 409, "This room has no teams", nil},
		{"a match room without teams", matchRoom.ID, "victim", "killer-token", valid, 409, "This room has no teams", nil},
		{"no player in the path", room.ID, "", "killer-token", valid, 400, "Invalid URL format. Expected: /api/rooms/{roomId}/players/{playerId}/team", nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			status, message := putTeamBody(t, st.server, tt.roomID, tt.player, tt.token, tt.body)
			if status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			st.assertEvents(t, tt.want...)
			if got := teamsOf(room); !maps.Equal(got, initial) {
				t.Errorf("teams = %v, want them unchanged", got)
			}
			// A refused move is no activity of a room
			for _, r := range []*GameRoom{room, freeRoom, matchRoom} {
				if roomActive(st.server, r) {
					t.Errorf("the refused move is activity of room %s", r.ID)
				}
			}
		})
	}

	t.Run("a role lost while the request was handled", func(t *testing.T) {
		// The handler's own check let the request in; the room's check in its hold refuses it
		rr := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPut, "/api/rooms/"+room.ID+"/players/victim/team", strings.NewReader(valid))
		master := room.playerByToken("killer-token")
		changed, err := room.movePlayerTeam("victim", "victim", team1)
		st.server.answerRoomAction(rr, req, room, master, deniedSetTeam, changed, err)
		var response RoomActionHTTPResponse
		if jsonErr := json.Unmarshal(rr.Body.Bytes(), &response); jsonErr != nil || rr.Code != http.StatusForbidden || response.Error != notGameMasterMessage {
			t.Errorf("status %d with body %s, want 403 with %q", rr.Code, rr.Body.String(), notGameMasterMessage)
		}
		st.assertEvents(t, deniedEvent(deniedSetTeam, deniedNotGameMaster, room))
		if got := teamsOf(room); !maps.Equal(got, initial) {
			t.Errorf("teams = %v, want them unchanged", got)
		}
		if roomActive(st.server, room) {
			t.Error("the refused move is activity of the room")
		}
	})

	t.Run("a bot that is the game master", func(t *testing.T) {
		// The role never passes to a bot player; the test gives it one to check that a move by
		// a bot player records no activity
		botRoom, _ := newRoomWithID(t, "bot-room", WithRounds(3), WithTeams())
		addBotPlayer(t, botRoom, "robot")
		botRoom.setGameMaster("robot")
		st.server.roomManager.AddGameRoom(botRoom)
		t.Cleanup(func() { st.server.roomManager.RemoveGameRoom(botRoom.ID) })
		if status, message := putTeamBody(t, st.server, botRoom.ID, "robot", "robot-token", `{"team": 2}`); status != 200 || message != "" {
			t.Fatalf("status %d with error %q, want 200", status, message)
		}
		if got := roomPlayer(t, botRoom, "robot").Team(); got != team2 {
			t.Errorf("the robot is on team %d, want 2", got)
		}
		// Nothing a bot player does is activity of its room
		if roomActive(st.server, botRoom) {
			t.Error("the move of a bot is activity of the room")
		}
	})

	t.Run("another method", func(t *testing.T) {
		rr := httptest.NewRecorder()
		st.server.routeRoomRequest(rr, httptest.NewRequest(http.MethodPost, "/api/rooms/"+room.ID+"/players/victim/team", strings.NewReader(valid)))
		if rr.Code != http.StatusMethodNotAllowed {
			t.Errorf("POST: status %d, want 405", rr.Code)
		}
	})

	t.Run("a CORS preflight", func(t *testing.T) {
		rr := httptest.NewRecorder()
		st.server.routeRoomRequest(rr, httptest.NewRequest(http.MethodOptions, "/api/rooms/"+room.ID+"/players/victim/team", nil))
		if rr.Code != http.StatusOK || rr.Header().Get("Access-Control-Allow-Methods") != "PUT, OPTIONS" {
			t.Errorf("OPTIONS: status %d with Access-Control-Allow-Methods %q, want 200 with PUT, OPTIONS", rr.Code, rr.Header().Get("Access-Control-Allow-Methods"))
		}
	})

	t.Run("the game master", func(t *testing.T) {
		if status, message := putTeamBody(t, st.server, room.ID, "victim", "killer-token", valid); status != 200 || message != "" {
			t.Fatalf("status %d with error %q, want 200", status, message)
		}
		st.assertEvents(t)
		if got, want := teamsOf(room), map[string]int{"killer": team1, "victim": team1}; !maps.Equal(got, want) {
			t.Errorf("teams = %v, want %v", got, want)
		}
		if !roomActive(st.server, room) {
			t.Error("the move is no activity of the room")
		}
	})
}

// roomActive reports whether the server has recorded activity of the room.
func roomActive(s *Server, room *GameRoom) bool {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	_, active := s.lastActivity[room.ID]
	return active
}

// Moves of the game master race ticks that start and end rounds, a player's own switches, the
// exit of a moved player and the game master's exit. Run under the race detector (task
// be:test:race).
func TestMovePlayerTeam_Concurrent(t *testing.T) {
	t.Parallel()

	t.Run("a role lost before the hold moves nobody", func(t *testing.T) {
		t.Parallel()
		room, _ := newRoomWithID(t, "room-id", WithRounds(3), WithTeams())
		room.setGameMaster("victim")
		if _, err := room.movePlayerTeam("killer", "victim", team1); !errors.Is(err, errNotGameMaster) {
			t.Errorf("a move of a former game master: error %v, want %v", err, errNotGameMaster)
		}
		if got, want := teamsOf(room), map[string]int{"killer": team1, "victim": team2}; !maps.Equal(got, want) {
			t.Errorf("teams = %v, want %v", got, want)
		}
	})

	for run := range 20 {
		t.Run(fmt.Sprintf("run %d", run), func(t *testing.T) {
			t.Parallel()
			room, clock := newRoomWithID(t, "room-id", WithRounds(3), WithTeams(), withWallClock(newWallClock().Now))
			for _, id := range []string{"third", "fourth", "fifth", "sixth"} {
				addPlayer(t, room, id)
			}
			room.setConnectedPlayers(map[string]bool{"killer": true, "victim": true, "third": true, "fourth": true, "fifth": true, "sixth": true})
			var arrows atomic.Int64
			// exits counts the exits that have started; an exit may leave a team empty, a move never
			var exits atomic.Int32
			// fourthGone is set once the fourth has left the room
			var fourthGone atomic.Bool

			check := func() {
				room.simLock.Lock()
				defer room.simLock.Unlock()
				counts := map[int]int{}
				for _, player := range room.playerObjects() {
					team := player.Team()
					if team != team1 && team != team2 {
						t.Errorf("%s has team %d", player.GetID(), team)
					}
					counts[team]++
				}
				if room.match.phase != types.MatchPhaseWaiting && (counts[team1] == 0 || counts[team2] == 0) && exits.Load() == 0 {
					t.Errorf("phase %s with teams %v before anyone left", room.match.phase, counts)
				}
			}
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
			// move asks, as whoever is the game master now, for a move, and checks the outcome
			move := func(id string, team int) {
				gone := fourthGone.Load()
				_, err := room.movePlayerTeam(room.GameMasterID(), id, team)
				var conflict roomConflict
				switch {
				case errors.Is(err, errNotGameMaster):
					// The role passed between the read and the hold
				case err == nil, errors.As(err, &conflict):
					if id == "fourth" && gone {
						t.Errorf("a move of the fourth after it left: error %v, want %v", err, errPlayerNotInRoom)
					}
				case errors.Is(err, errPlayerNotInRoom):
					if id != "fourth" {
						t.Errorf("a move of %s: error %v", id, err)
					}
				default:
					t.Errorf("a move of %s: unexpected error %v", id, err)
				}
			}

			runConcurrently(7, func(i int) {
				switch i {
				case 0:
					// Each tick moves on half a second, so the countdowns run out and rounds start
					for range 300 {
						clock.Advance(500 * time.Millisecond)
						applyEvent(room, roomTick(room))
					}
				case 1:
					for step := range 300 {
						shootSomeone(step)
					}
				case 2:
					for range 50 {
						runtime.Gosched()
					}
					exits.Add(1)
					room.RemovePlayer("killer")
				case 3:
					for range 80 {
						runtime.Gosched()
					}
					exits.Add(1)
					room.RemovePlayer("fourth")
					fourthGone.Store(true)
				case 4:
					for range 200 {
						room.switchTeam("victim")
					}
				case 5:
					for step := range 300 {
						move([]string{"third", "fourth", "fifth"}[step%3], team1+step%2)
					}
				case 6:
					for range 300 {
						check()
					}
				}
			})
			check()
			if _, err := room.movePlayerTeam(room.GameMasterID(), "fourth", team1); !errors.Is(err, errPlayerNotInRoom) {
				t.Errorf("a move of the fourth after it left: error %v, want %v", err, errPlayerNotInRoom)
			}
		})
	}
}

func TestPeers_MovePlayerTeam(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	owner, other := pods[0], pods[1]
	room, player, err := NewGameWithPlayerAndTrainingConfig("room", "player", "testdata/flat.json", nil, nil, WithRounds(3), WithTeams())
	if err != nil {
		t.Fatal(err)
	}
	owner.roomManager.AddGameRoom(room)
	addPlayer(t, room, "second")
	if got := roomPlayer(t, room, "second").Team(); got != team2 {
		t.Fatalf("the second is on team %d, want 2", got)
	}
	path := "/api/rooms/" + room.ID + "/players/second/team"

	wrong := peerRequest{method: http.MethodPut, path: path, body: `{"team": 1}`, header: map[string]string{"X-Player-Token": "wrong"}}
	wrong.do(t, other.url).checkError(t, http.StatusForbidden, "Player token is not authorized for this room")

	request := peerRequest{method: http.MethodPut, path: path, body: `{"team": 1}`, header: map[string]string{"X-Player-Token": player.Token}}
	got := request.do(t, other.url)
	if got.status != http.StatusOK || got.body["success"] != true {
		t.Fatalf("got %d %v, want the move accepted", got.status, got.body)
	}
	got.checkCORS(t)
	if team := roomPlayer(t, room, "second").Team(); team != team1 {
		t.Errorf("the second is on team %d on the owner, want 1", team)
	}
}
