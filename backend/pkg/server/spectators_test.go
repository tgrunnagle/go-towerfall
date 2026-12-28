package server

import (
	"encoding/json"
	"slices"
	"testing"
	"time"

	"go-ws-server/pkg/server/types"
)

// spectatorsUntil reads messages until a Spectators message with the names want, and fails if
// none comes within a few seconds. Lists must come with a number, from 1.
func (c *playerClient) spectatorsUntil(want ...string) {
	c.t.Helper()
	if err := c.ws.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		c.t.Fatal(err)
	}
	for {
		var msg types.Message
		if err := c.ws.ReadJSON(&msg); err != nil {
			c.t.Fatalf("waiting for Spectators with %v: %v", want, err)
		}
		if msg.Type != "Spectators" {
			continue
		}
		var update types.SpectatorUpdate
		if err := json.Unmarshal(msg.Payload, &update); err != nil {
			c.t.Fatal(err)
		}
		if update.Spectators == nil || update.Seq < 1 {
			c.t.Fatalf("Spectators %s, want a list and a seq from 1", msg.Payload)
		}
		if slices.Equal(update.Spectators, want) {
			return
		}
	}
}

// The number grows with every list, and the names are those at that moment.
func TestNextSpectatorList_Seq(t *testing.T) {
	t.Parallel()
	room, _ := newManualClockRoom(t, nil)
	for i, want := range [][]string{{}, {"victim"}, {"victim"}, {}} {
		switch i {
		case 1:
			room.setSpectator("victim", true)
		case 3:
			room.setSpectator("victim", false)
		}
		if names, seq := room.nextSpectatorList(); !slices.Equal(names, want) || seq != int64(i+1) {
			t.Errorf("list %v with seq %d, want %v with %d", names, seq, want, i+1)
		}
	}
}

func TestSendSpectatorUpdate_LastSpectatorLeaves_SendsEmptyList(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	second := joinRoom(t, st.server, created, "second", false)
	spectator := joinRoom(t, st.server, created, "Ann", true)

	// The spectator is in the room before anyone connects, so an empty list can only come from
	// its exit
	players := []*playerClient{
		st.connect(room, created.PlayerID, created.PlayerToken),
		st.connect(room, second.PlayerID, second.PlayerToken),
	}
	watching := st.connect(room, spectator.PlayerID, spectator.PlayerToken)
	for _, player := range players {
		player.spectatorsUntil("Ann")
	}

	watching.exit()
	for _, player := range players {
		player.spectatorsUntil()
	}
}
