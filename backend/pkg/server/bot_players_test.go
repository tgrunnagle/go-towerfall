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

// makeInactive sets the last activity of a room to longer ago than the cleanup allows.
func makeInactive(s *Server, room *GameRoom) time.Time {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	s.lastActivity[room.ID] = time.Now().Add(-ROOM_INACTIVE_TIMEOUT - time.Minute)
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

// A person who closes the page stays a player of the room, so they can rejoin. With only bots
// connected, the room goes once no person has been connected for ROOM_UNATTENDED_TIMEOUT, unless
// its client may drive it over HTTP alone.
func TestCleanup_OnlyBotsConnected_RoomRemoved(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		req  CreateGameHTTPRequest
		// person is whether a person is still connected when the time is up
		person bool
		stays  bool
	}{
		{name: "person gone", req: freePlayRequest},
		{name: "person gone from a match", req: CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 3}},
		{name: "person still connected", req: freePlayRequest, person: true, stays: true},
		{name: "training room", req: CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", TrainingMode: true}, stays: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			created, room := st.create(tt.req)
			for range 2 {
				bot := joinBot(t, st.server, created)
				st.connect(room, bot.PlayerID, bot.PlayerToken)
			}
			person := st.connect(room, created.PlayerID, created.PlayerToken)
			if !tt.person {
				_ = person.ws.Close()
				waitUntil(t, "the person's connection is gone", func() bool { return personConnections(st.server, room) == 0 })
			}

			// The person may come back for a while
			st.server.cleanupInactiveRooms()
			if !roomExists(st.server, room) {
				t.Fatal("the room was removed at once, want time for the person to come back")
			}

			st.server.serverLock.Lock()
			st.server.lastPersonConnected[room.ID] = time.Now().Add(-ROOM_UNATTENDED_TIMEOUT - time.Second)
			st.server.serverLock.Unlock()
			st.take()
			st.server.cleanupInactiveRooms()
			if got := roomExists(st.server, room); got != tt.stays {
				t.Fatalf("the room exists: %v, want %v", got, tt.stays)
			}
			if !tt.stays {
				st.assertEvents(t, siemEvent{"towerfall.room.removed", map[string]any{"room.id": room.ID, "room.mode": roomModeAttribute(room).Value.AsString(), "reason": "unattended"}})
			}
		})
	}
}

// personConnections counts the connections of people to a room.
func personConnections(s *Server, room *GameRoom) int {
	s.serverLock.Lock()
	defer s.serverLock.Unlock()
	n := 0
	for _, conn := range s.connectionsByRoom[room.ID] {
		if !conn.isBot {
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
