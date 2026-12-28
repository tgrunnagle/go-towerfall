package server

import (
	"errors"
	"net/http"
	"net/netip"
	"reflect"
	"slices"
	"testing"
)

// drawCodes makes the server draw these room codes, one after the other, and then the last one
// again and again. It returns how many the server has drawn.
func drawCodes(s *Server, codes ...string) *int {
	drawn := new(int)
	s.newRoomCode = func() string {
		code := codes[min(*drawn, len(codes)-1)]
		*drawn++
		return code
	}
	return drawn
}

// newRoomWithCode returns a room that no server holds yet.
func newRoomWithCode(t *testing.T, code string, opts ...RoomOption) *GameRoom {
	t.Helper()
	room, _, err := NewGameWithPlayerAndTrainingConfig("room", "player", "testdata/flat.json", nil, nil, opts...)
	if err != nil {
		t.Fatal(err)
	}
	room.RoomCode = code
	return room
}

func TestRoomManager_AddGameRoomBelowLimit_CodeTaken_Refuses(t *testing.T) {
	t.Parallel()
	for name, held := range map[string]*GameRoom{
		"by a room with a tick loop": newRoomWithCode(t, "AAAA"),
		"by a stepped room":          newRoomWithCode(t, "AAAA", AsStepped()),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			manager := NewRoomManager()
			manager.AddGameRoom(held)
			added := false
			onAdd := func() { added = true }

			if err := manager.AddGameRoomBelowLimit(newRoomWithCode(t, "AAAA"), MaxRooms, onAdd); !errors.Is(err, errRoomCodeTaken) {
				t.Errorf("AddGameRoomBelowLimit with a taken code = %v, want %v", err, errRoomCodeTaken)
			}
			if ids := manager.GetGameRoomIDs(); !slices.Equal(ids, []string{held.ID}) || added {
				t.Errorf("rooms %v, onAdd ran %v, want only the held room and no onAdd", ids, added)
			}

			if err := manager.AddGameRoomBelowLimit(newRoomWithCode(t, "BBBB"), MaxRooms, onAdd); err != nil || !added {
				t.Errorf("AddGameRoomBelowLimit with a free code = %v, onAdd ran %v, want no error and true", err, added)
			}
		})
	}
}

func TestRoomManager_AddGameRoomBelowLimit_AtLimitAndCodeTaken_LimitWins(t *testing.T) {
	t.Parallel()
	client := netip.MustParsePrefix("203.0.113.1/32")
	tests := []struct {
		name     string
		held     int
		maxRooms int
		want     error
	}{
		{"room limit", 1, 1, errTooManyRooms},
		{"open-room limit", MaxOpenRoomsPerClient, MaxRooms, errTooManyOpenRooms},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			manager := NewRoomManager()
			for range tt.held {
				manager.AddGameRoom(newRoomWithCode(t, "AAAA", withCreator(client)))
			}
			err := manager.AddGameRoomBelowLimit(newRoomWithCode(t, "AAAA", withCreator(client)), tt.maxRooms, func() { t.Error("onAdd ran") })
			if !errors.Is(err, tt.want) {
				t.Errorf("AddGameRoomBelowLimit = %v, want %v", err, tt.want)
			}
			if got := len(manager.GetGameRoomIDs()); got != tt.held {
				t.Errorf("%d rooms, want %d", got, tt.held)
			}
		})
	}
}

func TestHandleCreateGame_CodeTakenLocally_DrawsNewCode(t *testing.T) {
	t.Parallel()
	stepped := CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", TrainingMode: true, Stepped: true}
	for name, req := range map[string]CreateGameHTTPRequest{"with a tick loop": freePlayRequest, "stepped": stepped} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			st := newSIEMTest(t)
			drawn := drawCodes(st.server, "AAAA", "AAAA", "BBBB")
			first, firstRoom := st.create(freePlayRequest)
			second, secondRoom := st.createKeepingEvents(req)

			if first.RoomCode != "AAAA" || second.RoomCode != "BBBB" || *drawn != 3 {
				t.Errorf("room codes %q and %q after %d draws, want AAAA and BBBB after 3", first.RoomCode, second.RoomCode, *drawn)
			}
			for code, want := range map[string]*GameRoom{"AAAA": firstRoom, "BBBB": secondRoom} {
				if got, _ := st.server.roomManager.GetGameRoomByCode(code); got != want {
					t.Errorf("the room with code %s is not the one that was created with it", code)
				}
			}
			var names []string
			for _, event := range st.takeEvents(t) {
				names = append(names, event.name)
			}
			if want := []string{"towerfall.room.created", "towerfall.player.joined"}; !reflect.DeepEqual(names, want) {
				t.Errorf("events %v, want each of %v once", names, want)
			}
		})
	}
}

func TestHandleCreateGame_NoFreeCode_ServiceUnavailable(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	drawn := drawCodes(st.server, "AAAA")
	_, room := st.create(freePlayRequest)
	*drawn = 0

	rr := doJSON(t, st.server.HandleCreateGame, http.MethodPost, "/api/createGame", freePlayRequest, nil)
	assertRefused(t, rr, http.StatusServiceUnavailable, serverFullError)
	if *drawn != maxRoomCodeDraws {
		t.Errorf("%d codes drawn, want %d", *drawn, maxRoomCodeDraws)
	}
	if ids := st.server.roomManager.GetGameRoomIDs(); !slices.Equal(ids, []string{room.ID}) {
		t.Errorf("rooms %v, want only the first, %s", ids, room.ID)
	}
	st.assertEvents(t)
}
