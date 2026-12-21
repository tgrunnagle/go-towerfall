package server

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/types"
)

// spectatorsUntil reads messages until a Spectators message with the payload want, and fails
// if none comes within a few seconds.
func (c *playerClient) spectatorsUntil(want string) {
	c.t.Helper()
	if err := c.ws.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		c.t.Fatal(err)
	}
	for {
		var msg types.Message
		if err := c.ws.ReadJSON(&msg); err != nil {
			c.t.Fatalf("waiting for Spectators with %s: %v", want, err)
		}
		if msg.Type == "Spectators" && string(msg.Payload) == want {
			return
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
		player.spectatorsUntil(`{"spectators":["Ann"]}`)
	}

	watching.exit()
	for _, player := range players {
		player.spectatorsUntil(`{"spectators":[]}`)
	}
}
