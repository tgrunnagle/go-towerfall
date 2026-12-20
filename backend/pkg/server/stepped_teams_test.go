package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"testing"

	"go-ws-server/pkg/server/constants"
)

// createSteppedTeamsRoom creates a stepped training room on the default map through the handler,
// with teams when teams is true, and with disableRespawn when disableRespawn is true.
func createSteppedTeamsRoom(t *testing.T, s *Server, teams, disableRespawn bool) CreateGameHTTPResponse {
	t.Helper()
	rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
		PlayerName:     "first",
		RoomName:       "stepped",
		MapType:        "default",
		TrainingMode:   true,
		Stepped:        true,
		Teams:          teams,
		DisableRespawn: disableRespawn,
	}, nil)
	if rr.Code != http.StatusOK {
		t.Fatalf("create stepped room: status %d, body %s", rr.Code, rr.Body.String())
	}
	var resp CreateGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("Failed to decode create response: %v", err)
	}
	return resp
}

// joinKind is who joins: a player, a spectator or a bot player.
type joinKind int

const (
	joinAsPlayer joinKind = iota
	joinAsSpectator
	joinAsBot
)

// postJoin posts a join of a player named name to the room, as kind, asking for team unless it is
// nil, and returns the status and the decoded response.
func postJoin(t *testing.T, s *Server, roomCode, password, name string, team *int, kind joinKind) (int, JoinGameHTTPResponse) {
	t.Helper()
	rr := doJSON(t, s.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
		PlayerName:   name,
		RoomCode:     roomCode,
		RoomPassword: password,
		IsSpectator:  kind == joinAsSpectator,
		IsBot:        kind == joinAsBot,
		Team:         team,
	}, nil)
	var resp JoinGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatalf("Failed to decode join response (status %d): %v; body %s", rr.Code, err, rr.Body.String())
	}
	return rr.Code, resp
}

// joinOnTeam joins a player to the room through the handler, on team unless it is nil.
func joinOnTeam(t *testing.T, s *Server, created CreateGameHTTPResponse, name string, team *int) string {
	t.Helper()
	status, resp := postJoin(t, s, created.RoomCode, created.RoomPassword, name, team, joinAsPlayer)
	if status != http.StatusOK || !resp.Success {
		t.Fatalf("join %s on team %v: status %d, error %q", name, team, status, resp.Error)
	}
	return resp.PlayerID
}

// stateTeams returns the team in each player's state, and leaves out a player whose state has
// none.
func stateTeams(t *testing.T, states map[string]map[string]interface{}, ids []string) map[string]int {
	t.Helper()
	teams := make(map[string]int)
	for _, id := range ids {
		state, ok := states[id]
		if !ok {
			t.Fatalf("player %s missing from objectStates", id)
		}
		if team, ok := state[constants.StateTeam]; ok {
			number, isNumber := team.(float64)
			if !isNumber {
				t.Fatalf("player %s state team = %v, want a number", id, team)
			}
			teams[id] = int(number)
		}
	}
	return teams
}

// steppedTeam is a stepped room with teams and four players, created and joined through the
// handlers: the first, its teammate, and the two opponents, on teams 1, 1, 2 and 2.
type steppedTeam struct {
	room                           *GameRoom
	created                        CreateGameHTTPResponse
	first, teammate, opponent, far string
}

func newSteppedTeam(t *testing.T, s *Server, disableRespawn bool) steppedTeam {
	t.Helper()
	created := createSteppedTeamsRoom(t, s, true, disableRespawn)
	team := steppedTeam{
		created:  created,
		first:    created.PlayerID,
		teammate: joinOnTeam(t, s, created, "teammate", new(1)),
		opponent: joinOnTeam(t, s, created, "opponent", new(2)),
		far:      joinOnTeam(t, s, created, "far", new(2)),
	}
	team.room = mustRoom(t, s, created.RoomID)
	return team
}

func (st steppedTeam) entry() TrainingStepRoomRequest {
	return TrainingStepRoomRequest{RoomID: st.room.ID, PlayerToken: st.created.PlayerToken}
}

func TestSteppedRoom_Teams_JoinTeam(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		teams bool
		// joins are the teams the three players who join ask for, nil for none
		joins []*int
		// want are the teams of the creator and the three players, NoTeam for none in the state
		want []int
	}{
		{name: "each join names its team", teams: true, joins: []*int{new(1), new(2), new(2)}, want: []int{1, 1, 2, 2}},
		{name: "no join names a team", teams: true, joins: []*int{nil, nil, nil}, want: []int{1, 2, 1, 2}},
		{name: "joins with and without a team", teams: true, joins: []*int{new(1), nil, nil}, want: []int{1, 1, 2, 2}},
		{name: "a room without teams", teams: false, joins: []*int{nil, nil, nil}, want: []int{0, 0, 0, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := newSteppedServer(t)
			created := createSteppedTeamsRoom(t, s, tt.teams, false)
			ids := []string{created.PlayerID}
			for i, team := range tt.joins {
				ids = append(ids, joinOnTeam(t, s, created, fmt.Sprintf("player%d", i+2), team))
			}
			want := make(map[string]int)
			for i, team := range tt.want {
				if team != 0 {
					want[ids[i]] = team
				}
			}
			entry := TrainingStepRoomRequest{RoomID: created.RoomID, PlayerToken: created.PlayerToken, Reset: true}
			for reset := 1; reset <= 2; reset++ {
				states := mustStep(t, s, 1, entry)[0].ObjectStates
				if got := stateTeams(t, states, ids); !maps.Equal(got, want) {
					t.Errorf("reset %d: teams in the states = %v, want %v", reset, got, want)
				}
			}
		})
	}
}

func TestHandleJoinGame_Team(t *testing.T) {
	t.Parallel()

	const needsSteppedTeams = "team requires a stepped room with teams"
	const oneOrTwo = "team must be 1 or 2"
	s := newSteppedServer(t)
	createIn := func(request CreateGameHTTPRequest) CreateGameHTTPResponse {
		t.Helper()
		request.PlayerName, request.RoomName, request.MapType = "first", "room", "default"
		rr := doJSON(t, s.HandleCreateGame, http.MethodPost, "/api/createGame", request, nil)
		var resp CreateGameHTTPResponse
		if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil || rr.Code != http.StatusOK {
			t.Fatalf("create: status %d, error %v, body %s", rr.Code, err, rr.Body.String())
		}
		return resp
	}
	rooms := map[string]CreateGameHTTPResponse{
		"match":         createIn(CreateGameHTTPRequest{RoundsToWin: 3, Teams: true}),
		"free play":     createIn(CreateGameHTTPRequest{}),
		"stepped":       createIn(CreateGameHTTPRequest{TrainingMode: true, Stepped: true}),
		"stepped teams": createIn(CreateGameHTTPRequest{TrainingMode: true, Stepped: true, Teams: true}),
	}

	tests := []struct {
		name      string
		room      string
		team      *int
		kind      joinKind
		password  string
		status    int
		wantError string
	}{
		{name: "team 1 in a match room with teams", room: "match", team: new(1), status: http.StatusBadRequest, wantError: needsSteppedTeams},
		{name: "team 2 in a room in free play", room: "free play", team: new(2), status: http.StatusBadRequest, wantError: needsSteppedTeams},
		{name: "team 1 in a stepped room without teams", room: "stepped", team: new(1), status: http.StatusBadRequest, wantError: needsSteppedTeams},
		{name: "team 3", room: "stepped teams", team: new(3), status: http.StatusBadRequest, wantError: oneOrTwo},
		{name: "team 0", room: "stepped teams", team: new(0), status: http.StatusBadRequest, wantError: oneOrTwo},
		{name: "team -1 in a room in free play", room: "free play", team: new(-1), status: http.StatusBadRequest, wantError: oneOrTwo},
		{name: "a spectator with a team", room: "stepped teams", team: new(1), kind: joinAsSpectator, status: http.StatusBadRequest, wantError: "team cannot be combined with isSpectator"},
		{name: "a bot with team 1 in a match room with teams", room: "match", team: new(1), kind: joinAsBot, status: http.StatusBadRequest, wantError: needsSteppedTeams},
		{name: "a wrong password with a team", room: "match", team: new(1), password: "WRONG", status: http.StatusInternalServerError, wantError: "invalid room password"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			created := rooms[tt.room]
			room := mustRoom(t, s, created.RoomID)
			before := room.GetNumberOfConnectedPlayers()
			password := created.RoomPassword
			if tt.password != "" {
				password = tt.password
			}
			status, resp := postJoin(t, s, created.RoomCode, password, "joiner", tt.team, tt.kind)
			if status != tt.status || resp.Success || resp.Error != tt.wantError {
				t.Errorf("status %d, success %v, error %q; want %d and %q", status, resp.Success, resp.Error, tt.status, tt.wantError)
			}
			if after := room.GetNumberOfConnectedPlayers(); after != before {
				t.Errorf("the room has %d players after the refused join, want %d", after, before)
			}
		})
	}

	for _, accepted := range []struct {
		name string
		kind joinKind
	}{
		{name: "a player on team 2 in a stepped room with teams", kind: joinAsPlayer},
		{name: "a bot on team 2 in a stepped room with teams", kind: joinAsBot},
	} {
		t.Run(accepted.name, func(t *testing.T) {
			created := rooms["stepped teams"]
			status, resp := postJoin(t, s, created.RoomCode, created.RoomPassword, "joiner", new(2), accepted.kind)
			if status != http.StatusOK || !resp.Success {
				t.Fatalf("status %d, error %q, want 200", status, resp.Error)
			}
			room := mustRoom(t, s, created.RoomID)
			if got := roomPlayer(t, room, resp.PlayerID).Team(); got != team2 {
				t.Errorf("the player is on team %d, want 2", got)
			}
			if player, _ := room.GetPlayer(resp.PlayerID); player.IsBot != (accepted.kind == joinAsBot) {
				t.Errorf("isBot = %v, want %v", player.IsBot, accepted.kind == joinAsBot)
			}
		})
	}
}

func TestSteppedRoom_Teams_NoSwitch(t *testing.T) {
	t.Parallel()

	const fixed = "Teams are fixed in a training room"
	tests := []struct {
		name  string
		teams bool
		// player is the player moved: "first" for the game master, "teammate" for the one that
		// joined it on team 1
		player string
		team   int
	}{
		{name: "a player to the other team", teams: true, player: "teammate", team: team2},
		{name: "the game master to the other team", teams: true, player: "first", team: team2},
		{name: "a player to its own team", teams: true, player: "teammate", team: team1},
		{name: "a stepped room without teams", teams: false, player: "teammate", team: team1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := newSteppedServer(t)
			created := createSteppedTeamsRoom(t, s, tt.teams, false)
			var joinTeam *int
			if tt.teams {
				joinTeam = new(1)
			}
			ids := map[string]string{"first": created.PlayerID, "teammate": joinOnTeam(t, s, created, "teammate", joinTeam)}
			room := mustRoom(t, s, created.RoomID)
			before := teamsOf(room)

			status, message := putTeamBody(t, s, room.ID, ids[tt.player], created.PlayerToken, fmt.Sprintf(`{"team": %d}`, tt.team))
			if status != http.StatusConflict || message != fixed {
				t.Errorf("status %d with error %q, want 409 with %q", status, message, fixed)
			}
			// A player's own switch (SwitchTeam) is refused by setTeamLocked in a stepped room too
			if room.switchTeam(ids["teammate"]) {
				t.Error("the teammate switched teams")
			}
			if got := teamsOf(room); !maps.Equal(got, before) {
				t.Errorf("teams = %v, want them unchanged from %v", got, before)
			}
		})
	}
}

func TestSteppedRoom_Teams_ArrowPassesTeammate(t *testing.T) {
	t.Parallel()

	s := newSteppedServer(t)
	st := newSteppedTeam(t, s, true)
	first, teammate, opponent := roomPlayer(t, st.room, st.first), roomPlayer(t, st.room, st.teammate), roomPlayer(t, st.room, st.opponent)
	// The arrow flies to the right through the teammate and into the opponent behind it; the
	// far opponent stands on the floor away from them all
	placePlayer(st.room, first, openX-100, openY)
	placePlayer(st.room, teammate, openX, openY)
	placePlayer(st.room, opponent, openX+50, openY)
	placePlayer(st.room, roomPlayer(t, st.room, st.far), 100, groundY)
	placeArrow(st.room, "arrow", first, openX-35, openY, false)

	result := mustStep(t, s, 10, st.entry())[0]

	if stateBool(t, result.ObjectStates, st.teammate, constants.StateDead) {
		t.Error("the teammate is dead, want the arrow to pass through it")
	}
	if !stateBool(t, result.ObjectStates, st.opponent, constants.StateDead) {
		t.Error("the opponent behind the teammate is alive, want it killed")
	}
	if kills := result.PlayerStats[st.first].Kills; kills != 1 {
		t.Errorf("shooter kills = %d, want 1", kills)
	}
	if deaths := result.PlayerStats[st.teammate].Deaths; deaths != 0 {
		t.Errorf("teammate deaths = %d, want 0", deaths)
	}

	// With disableRespawn the opponent stays dead until the reset
	result = mustStep(t, s, 50, st.entry())[0]
	if !stateBool(t, result.ObjectStates, st.opponent, constants.StateDead) {
		t.Error("the opponent has respawned, want it dead until the reset")
	}
}

func TestSteppedRoom_Teams_NoFriendlyStomp(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		target    func(st steppedTeam) string
		wantKills int
	}{
		{name: "on a teammate", target: func(st steppedTeam) string { return st.teammate }, wantKills: 0},
		{name: "on an opponent", target: func(st steppedTeam) string { return st.opponent }, wantKills: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := newSteppedServer(t)
			st := newSteppedTeam(t, s, true)
			target := tt.target(st)
			stomper := roomPlayer(t, st.room, st.first)
			placePlayer(st.room, stomper, openX, groundY-60)
			stomper.SetState(constants.StateDy, fastestFall)
			placePlayer(st.room, roomPlayer(t, st.room, target), openX, groundY)
			// Everyone else stands on the floor away from them
			for i, id := range []string{st.teammate, st.opponent, st.far} {
				if id != target {
					placePlayer(st.room, roomPlayer(t, st.room, id), 100+float64(i)*60, groundY)
				}
			}

			result := mustStep(t, s, 10, st.entry())[0]

			if kills := result.PlayerStats[st.first].Kills; kills != tt.wantKills {
				t.Errorf("stomper kills = %d, want %d", kills, tt.wantKills)
			}
			if dead := stateBool(t, result.ObjectStates, target, constants.StateDead); dead != (tt.wantKills == 1) {
				t.Errorf("target dead = %v, want %v", dead, tt.wantKills == 1)
			}
			for _, id := range []string{st.first, st.teammate, st.opponent, st.far} {
				if id != target && stateBool(t, result.ObjectStates, id, constants.StateDead) {
					t.Errorf("player %s is dead, want it alive", id)
				}
			}
		})
	}
}

func TestNewGameRoom_Teams_RequireRoundsOrStepped(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		opts    []RoomOption
		wantErr error
	}{
		{name: "teams alone", opts: []RoomOption{WithTeams()}, wantErr: errTeamsWithoutRoundsOrStepped},
		{name: "teams in a stepped room", opts: []RoomOption{AsStepped(), WithTeams()}},
		{name: "teams with rounds", opts: []RoomOption{WithRounds(3), WithTeams()}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, err := NewGameRoom("room-id", "room", "PASSWORD", "ABCD", "meta/default.json", tt.opts...)
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("error = %v, want %v", err, tt.wantErr)
			}
			if tt.wantErr == nil && !room.teams {
				t.Error("the room has no teams, want teams")
			}
		})
	}
}
