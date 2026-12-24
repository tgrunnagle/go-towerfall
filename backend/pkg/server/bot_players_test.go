package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"go-ws-server/pkg/server/types"
)

// joinBot joins a room as a bot player through the API.
func joinBot(t *testing.T, s *Server, created CreateGameHTTPResponse) JoinGameHTTPResponse {
	t.Helper()
	rr := doJSON(t, s.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
		PlayerName: "bot", RoomCode: created.RoomCode, RoomPassword: created.RoomPassword, IsBot: true,
	}, nil)
	assertStatus(t, rr, http.StatusOK)
	var joined JoinGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &joined); err != nil {
		t.Fatalf("decoding the response: %v", err)
	}
	return joined
}

// makeInactive sets the last activity of a room to longer ago than ROOM_INACTIVE_TIMEOUT.
func makeInactive(s *Server, room *GameRoom) time.Time {
	return ageLastActivity(s, room, ROOM_INACTIVE_TIMEOUT+time.Minute)
}

// ageLastActivity sets the last activity of a room to the time given ago, and returns it.
func ageLastActivity(s *Server, room *GameRoom, ago time.Duration) time.Time {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	s.lastActivity[room.ID] = time.Now().Add(-ago)
	return s.lastActivity[room.ID]
}

func lastActivityOf(s *Server, room *GameRoom) time.Time {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	return s.lastActivity[room.ID]
}

func roomExists(s *Server, room *GameRoom) bool {
	_, exists := s.GetRoom(room.ID)
	return exists
}

func isPlayerIn(room *GameRoom, playerID string) func() bool {
	return func() bool {
		_, exists := room.GetPlayer(playerID)
		return exists
	}
}

func hasLeft(room *GameRoom, playerID string) func() bool {
	return func() bool { return !isPlayerIn(room, playerID)() }
}

// play sends every kind of input on a player's connection, and waits until the server has
// handled it: rejoining is answered after the input.
func play(client *playerClient, room *GameRoom, player *ConnectedPlayer) {
	client.t.Helper()
	client.key("D", true)
	client.send("ClientState", types.ClientStateRequest{Direction: 1})
	client.send("Click", types.PlayerClickRequest{X: 1, Y: 1, IsDown: true})
	client.rejoin(room, player)
}

// act submits an action of a player over HTTP.
func act(t *testing.T, s *Server, room *GameRoom, player *ConnectedPlayer) {
	t.Helper()
	rr := doJSON(t, s.HandleBotAction, http.MethodPost, "/api/rooms/"+room.ID+"/players/"+player.ID+"/action",
		types.BotActionRequest{Actions: []types.BotAction{keyAction("D", true)}}, map[string]string{"X-Player-Token": player.Token})
	assertStatus(t, rr, http.StatusOK)
}

func TestHandleJoinGame_BotSpectator_BadRequest(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	rr := doJSON(t, st.server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
		PlayerName: "bot", RoomCode: created.RoomCode, RoomPassword: created.RoomPassword, IsBot: true, IsSpectator: true,
	}, nil)
	assertRefused(t, rr, http.StatusBadRequest, "isBot cannot be combined with isSpectator")
	if got := room.GetNumberOfConnectedPlayers(); got != 1 {
		t.Errorf("the room holds %d, want only its creator", got)
	}
}

// Everything a bot does in a room, from its join to the loss of its connection, is no activity
// of the room. A person is in it all the time, but does nothing.
func TestCleanup_BotActivity_RoomRemoved(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	want := makeInactive(st.server, room)

	var bots []*playerClient
	for range 3 {
		joined := joinBot(t, st.server, created)
		bot := &ConnectedPlayer{ID: joined.PlayerID, Token: joined.PlayerToken}
		client := st.connect(room, bot.ID, bot.Token)
		play(client, room, bot)
		act(t, st.server, room, bot)
		bots = append(bots, client)
	}
	bots[0].exit()
	left := room.GetNumberOfConnectedPlayers()
	_ = bots[1].ws.Close()
	waitUntil(t, "the bot has left", func() bool { return room.GetNumberOfConnectedPlayers() < left })

	if got := lastActivityOf(st.server, room); !got.Equal(want) {
		t.Errorf("the last activity moved from %v to %v", want, got)
	}
	st.server.cleanupInactiveRooms()
	if roomExists(st.server, room) {
		t.Error("the room is still there, want it removed as inactive")
	}
}

func TestCleanup_PlayerActivity_RoomStays(t *testing.T) {
	t.Parallel()
	inputs := map[string]func(st *siemTest, created CreateGameHTTPResponse, room *GameRoom, player *ConnectedPlayer, client *playerClient){
		"messages": func(_ *siemTest, _ CreateGameHTTPResponse, _ *GameRoom, _ *ConnectedPlayer, client *playerClient) {
			client.key("D", true)
		},
		"action": func(st *siemTest, _ CreateGameHTTPResponse, room *GameRoom, player *ConnectedPlayer, _ *playerClient) {
			act(st.t, st.server, room, player)
		},
		"join": func(st *siemTest, created CreateGameHTTPResponse, _ *GameRoom, _ *ConnectedPlayer, _ *playerClient) {
			joinRoom(st.t, st.server, created, "third", false)
		},
		"lost connection": func(_ *siemTest, _ CreateGameHTTPResponse, _ *GameRoom, _ *ConnectedPlayer, client *playerClient) {
			_ = client.ws.Close()
		},
	}
	for name, input := range inputs {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			created, room := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", TrainingMode: true})
			joined := joinRoom(t, st.server, created, "second", false)
			player := &ConnectedPlayer{ID: joined.PlayerID, Token: joined.PlayerToken}
			client := st.connect(room, player.ID, player.Token)

			before := makeInactive(st.server, room)
			input(st, created, room, player, client)
			waitUntil(t, "the input counts as activity", func() bool { return lastActivityOf(st.server, room).After(before) })
			st.server.cleanupInactiveRooms()
			if !roomExists(st.server, room) {
				t.Error("the room was removed, want it to stay")
			}
		})
	}
}

func TestCleanup_OnlyBots_RoomRemoved(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		// person is who stays in the room with the bots, or empty for nobody
		person string
		stays  bool
	}{
		{"nobody else", "", false},
		{"a player", "player", true},
		{"a spectator", "spectator", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			created, room := st.create(freePlayRequest)
			for range 2 {
				bot := joinBot(t, st.server, created)
				st.connect(room, bot.PlayerID, bot.PlayerToken)
			}
			if tt.person != "" {
				joinRoom(t, st.server, created, tt.person, tt.person == "spectator")
			}
			st.server.cleanupInactiveRooms()
			if !roomExists(st.server, room) {
				t.Fatal("the room was removed while its creator was in it")
			}

			st.connect(room, created.PlayerID, created.PlayerToken).exit()
			st.server.cleanupInactiveRooms()
			if got := roomExists(st.server, room); got != tt.stays {
				t.Errorf("the room exists: %v, want %v", got, tt.stays)
			}
		})
	}
}

// AC1.1 and AC1.3 of #497: a connected person keeps a room open for 4 hours without any activity,
// unless it is a training room, and bots do not.
func TestCleanup_ConnectedPerson_RoomStays(t *testing.T) {
	t.Parallel()
	match := CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 3}
	training := CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", TrainingMode: true}
	tests := []struct {
		name string
		req  CreateGameHTTPRequest
		bots int
		// spectator is whether the one connected person is a spectator, and not the creator
		spectator bool
		// timeout is how long the room may go without activity
		timeout time.Duration
	}{
		{name: "spectator of bots in free play", req: freePlayRequest, bots: 2, spectator: true, timeout: 4 * time.Hour},
		{name: "spectator of bots in a match", req: match, bots: 2, spectator: true, timeout: 4 * time.Hour},
		{name: "idle player", req: freePlayRequest, timeout: 4 * time.Hour},
		{name: "spectator of a training room", req: training, spectator: true, timeout: 10 * time.Minute},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			created, room := st.create(tt.req)
			for range tt.bots {
				bot := joinBot(t, st.server, created)
				st.connect(room, bot.PlayerID, bot.PlayerToken)
			}
			if tt.spectator {
				watcher := joinRoom(t, st.server, created, "watcher", true)
				st.connect(room, watcher.PlayerID, watcher.PlayerToken)
			} else {
				st.connect(room, created.PlayerID, created.PlayerToken)
			}

			// Playing bots are no activity, so only the test moves the time of the last one
			ageLastActivity(st.server, room, tt.timeout-time.Minute)
			st.server.cleanupInactiveRooms()
			if !roomExists(st.server, room) {
				t.Fatalf("the room was removed after less than %v without activity", tt.timeout)
			}
			st.take()
			ageLastActivity(st.server, room, tt.timeout+time.Minute)
			st.server.cleanupInactiveRooms()
			if roomExists(st.server, room) {
				t.Fatalf("the room is still there after more than %v without activity", tt.timeout)
			}
			st.assertEvents(t, siemEvent{"towerfall.room.removed", map[string]any{"room.id": room.ID, "room.mode": roomModeAttribute(room).Value.AsString(), "reason": "inactive"}})
		})
	}
}

// A person who closes the page stays a player of the room, so they can rejoin. Once no person
// has been connected for ROOM_UNATTENDED_TIMEOUT the room goes, whether bots play on in it or
// not, unless its client may drive it over HTTP alone.
func TestCleanup_Unattended_RoomRemoved(t *testing.T) {
	t.Parallel()
	match := CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 3}
	training := CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", TrainingMode: true}
	tests := []struct {
		name string
		req  CreateGameHTTPRequest
		bots int
		// stay is who of the creator and a spectator is still connected when the time is up
		creatorStays, spectatorStays bool
		stays                        bool
	}{
		{name: "bots, person gone", req: freePlayRequest, bots: 2},
		{name: "bots, person gone from a match", req: match, bots: 2},
		{name: "no bots, person gone", req: freePlayRequest},
		{name: "person still connected", req: freePlayRequest, bots: 2, creatorStays: true, stays: true},
		{name: "spectator still connected", req: freePlayRequest, bots: 2, spectatorStays: true, stays: true},
		{name: "training room", req: training, bots: 2, stays: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			created, room := st.create(tt.req)
			for range tt.bots {
				bot := joinBot(t, st.server, created)
				st.connect(room, bot.PlayerID, bot.PlayerToken)
			}
			creator := st.connect(room, created.PlayerID, created.PlayerToken)
			joined := joinRoom(t, st.server, created, "watcher", true)
			spectator := st.connect(room, joined.PlayerID, joined.PlayerToken)
			// The people have done nothing for longer than a room without them may be inactive
			if !tt.req.TrainingMode {
				makeInactive(st.server, room)
				st.server.cleanupInactiveRooms()
				if !roomExists(st.server, room) {
					t.Fatal("the room was removed while people were connected")
				}
			}
			want := 2
			for _, left := range []struct {
				client *playerClient
				stays  bool
			}{{creator, tt.creatorStays}, {spectator, tt.spectatorStays}} {
				if !left.stays {
					_ = left.client.ws.Close()
					want--
				}
			}
			waitUntil(t, "the connections of the people who left are gone", func() bool { return personConnections(st.server, room) == want })

			// The people who left may come back for a while
			st.server.cleanupInactiveRooms()
			if !roomExists(st.server, room) {
				t.Fatal("the room was removed at once, want time for the people to come back")
			}

			ageLastPersonConnected(st.server, room)
			if got := botConnections(st.server, room); got != tt.bots {
				t.Fatalf("%d bots are connected, want %d", got, tt.bots)
			}
			st.take()
			st.server.cleanupInactiveRooms()
			if got := roomExists(st.server, room); got != tt.stays {
				t.Fatalf("the room exists: %v, want %v", got, tt.stays)
			}
			if tt.stays {
				return
			}
			st.assertEvents(t, siemEvent{"towerfall.room.removed", map[string]any{"room.id": room.ID, "room.mode": roomModeAttribute(room).Value.AsString(), "reason": "unattended"}})
			st.server.serverLock.Lock()
			_, activity := st.server.lastActivity[room.ID]
			_, person := st.server.lastPersonConnected[room.ID]
			st.server.serverLock.Unlock()
			if activity || person {
				t.Errorf("the server still records the removed room: last activity %v, last person connected %v", activity, person)
			}
		})
	}
}

// A person's disconnect starts the time over, and so does their return.
func TestCleanup_Unattended_DisconnectAndReturnRestartTime(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	bot := joinBot(t, st.server, created)
	st.connect(room, bot.PlayerID, bot.PlayerToken)
	person := st.connect(room, created.PlayerID, created.PlayerToken)

	aged := ageLastPersonConnected(st.server, room)
	_ = person.ws.Close()
	waitUntil(t, "the disconnect counts", func() bool { return lastPersonConnectedOf(st.server, room).After(aged) })
	st.server.cleanupInactiveRooms()
	if !roomExists(st.server, room) {
		t.Fatal("the room was removed right after the person left, want the time to start at the disconnect")
	}

	ageLastPersonConnected(st.server, room)
	st.connect(room, created.PlayerID, created.PlayerToken)
	st.server.cleanupInactiveRooms()
	if !roomExists(st.server, room) {
		t.Fatal("the room was removed though the person came back")
	}
}

// ageLastPersonConnected makes it ROOM_UNATTENDED_TIMEOUT and more since a person was seen in a
// room, and returns that time.
func ageLastPersonConnected(s *Server, room *GameRoom) time.Time {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	s.lastPersonConnected[room.ID] = time.Now().Add(-ROOM_UNATTENDED_TIMEOUT - time.Second)
	return s.lastPersonConnected[room.ID]
}

func lastPersonConnectedOf(s *Server, room *GameRoom) time.Time {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	return s.lastPersonConnected[room.ID]
}

// personConnections counts the connections of people to a room.
func personConnections(s *Server, room *GameRoom) int {
	return countConnections(s, room, false)
}

// botConnections counts the connections of bot players to a room.
func botConnections(s *Server, room *GameRoom) int {
	return countConnections(s, room, true)
}

func countConnections(s *Server, room *GameRoom, ofBots bool) int {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	n := 0
	for _, conn := range s.connectionsByRoom[room.ID] {
		if conn.isBot == ofBots {
			n++
		}
	}
	return n
}

func TestHandleDisconnect_Bot_LeavesRoom(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	joined := joinBot(t, st.server, created)
	bot := &ConnectedPlayer{ID: joined.PlayerID, Token: joined.PlayerToken}
	for room.GetNumberOfConnectedPlayers() < MaxRoomPlayers {
		joinRoom(t, st.server, created, "player", false)
	}
	join := func() *httptest.ResponseRecorder {
		return doJSON(t, st.server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
			PlayerName: "late", RoomCode: created.RoomCode, RoomPassword: created.RoomPassword,
		}, nil)
	}
	connections := func() int {
		st.server.serverLock.Lock()
		defer st.server.serverLock.Unlock()
		return len(st.server.connectionsByRoom[room.ID])
	}

	// A person keeps its place
	person := st.connect(room, created.PlayerID, created.PlayerToken)
	_ = person.ws.Close()
	waitUntil(t, "the connection of the person is gone", func() bool { return connections() == 0 })
	assertRefused(t, join(), http.StatusConflict, roomFullMessage)
	if !isPlayerIn(room, created.PlayerID)() {
		t.Error("the person left with its connection")
	}

	// A bot stays while it has another connection, and leaves with its last one
	first, second := st.connect(room, bot.ID, bot.Token), st.connect(room, bot.ID, bot.Token)
	_ = first.ws.Close()
	waitUntil(t, "the first connection of the bot is gone", func() bool { return connections() == 1 })
	second.rejoin(room, bot)
	if !isPlayerIn(room, bot.ID)() {
		t.Fatal("the bot left while it had a connection")
	}
	_ = second.ws.Close()
	waitUntil(t, "the bot has left", hasLeft(room, bot.ID))
	assertStatus(t, join(), http.StatusOK)
}

func TestCleanup_BotNeverConnected_Removed(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	person := joinRoom(t, st.server, created, "second", false)
	late, fresh, connected := joinBot(t, st.server, created), joinBot(t, st.server, created), joinBot(t, st.server, created)
	st.connect(room, connected.PlayerID, connected.PlayerToken)

	room.LockObject.Lock()
	for id, player := range room.Players {
		if id != fresh.PlayerID {
			player.joinedAt = time.Now().Add(-BOT_CONNECT_TIMEOUT - time.Second)
		}
	}
	room.LockObject.Unlock()
	st.server.cleanupInactiveRooms()

	for name, tt := range map[string]struct {
		playerID string
		stays    bool
	}{
		"a bot that never connected in time": {late.PlayerID, false},
		"a bot that joined just now":         {fresh.PlayerID, true},
		"a connected bot":                    {connected.PlayerID, true},
		"a person that never connected":      {person.PlayerID, true},
	} {
		if got := isPlayerIn(room, tt.playerID)(); got != tt.stays {
			t.Errorf("%s is in the room: %v, want %v", name, got, tt.stays)
		}
	}
}
