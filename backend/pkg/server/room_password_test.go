package server

import (
	"encoding/json"
	"net/http"
	"reflect"
	"testing"
)

func TestHandleJoinGame_WrongPassword_Forbidden(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)

	rr := doJSON(t, st.server.HandleJoinGame, http.MethodPost, "/api/joinGame", JoinGameHTTPRequest{
		PlayerName: "second", RoomCode: created.RoomCode, RoomPassword: "wrong",
	}, nil)
	assertRefused(t, rr, http.StatusForbidden, "invalid room password")
	var response JoinGameHTTPResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil || !reflect.DeepEqual(response, JoinGameHTTPResponse{Error: "invalid room password"}) {
		t.Errorf("response %+v (%v), want only the error", response, err)
	}
	if got := room.GetNumberOfConnectedPlayers(); got != 1 {
		t.Errorf("the room holds %d, want only its creator", got)
	}
}

func TestHandleResetGame_WrongPassword_Forbidden(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	room.RecordKill(created.PlayerID)

	reset := func(password string) (int, string) {
		return st.do(siemRequest{http.MethodPost, "/api/rooms/" + room.ID + "/reset", map[string]string{"X-Player-Token": created.PlayerToken}, ResetGameHTTPRequest{RoomPassword: password}})
	}
	kills := func() int {
		stats, _ := room.GetPlayerStats(created.PlayerID)
		return stats.Kills
	}
	if status, message := reset("wrong"); status != http.StatusForbidden || message != "Invalid room password" || kills() != 1 {
		t.Errorf("reset with a wrong password: status %d, error %q and %d kills left, want 403, %q and 1", status, message, kills(), "Invalid room password")
	}
	if status, _ := reset(created.RoomPassword); status != http.StatusOK || kills() != 0 {
		t.Errorf("reset with the right password: status %d and %d kills left, want 200 and 0", status, kills())
	}
}
