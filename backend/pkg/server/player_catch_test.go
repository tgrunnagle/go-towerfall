package server

import (
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
)

func TestPlayerCatch_SendsOneEvent(t *testing.T) {
	t.Parallel()

	room, clock := newManualClockRoom(t, nil)
	victim := roomPlayer(t, room, "victim")
	placePlayer(room, victim, openX, openY)
	victim.SetState(constants.StateArrowCount, 2)
	placeArrow(room, "arrow", roomPlayer(t, room, "killer"), openX, openY, false)
	applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
		"playerId": "victim", "isDown": true, "button": 2, "x": openX, "y": openY,
	}, 1, nil))

	caught := 0
	// Four ticks, all inside the window, so that a second use would be a second catch
	for tick := range 4 {
		clock.Advance(testTickInterval)
		update := eventUpdate(room, roomTick(room))
		if update == nil {
			t.Fatalf("tick %d sent no update", tick)
		}
		for _, event := range update.Events {
			switch event.Type {
			case game_objects.EventArrowCaught:
				caught++
				if event.Data["objectID"] != "victim" {
					t.Errorf("objectID = %v, want victim", event.Data["objectID"])
				}
				for _, key := range []string{"x", "y"} {
					if _, ok := event.Data[key].(float64); !ok {
						t.Errorf("%s = %v, want a number", key, event.Data[key])
					}
				}
				if state := update.ObjectStates["victim"]; state[constants.StateArrowCount] != 3 {
					t.Errorf("the update has %v arrows for the player, want 3", state[constants.StateArrowCount])
				}
			case game_objects.EventPlayerDied:
				t.Error("the player died")
			}
		}
	}
	if caught != 1 {
		t.Errorf("%d %s events, want 1", caught, game_objects.EventArrowCaught)
	}
	if got := storedArrowCount(t, victim); got != 3 {
		t.Errorf("%d arrows, want 3", got)
	}
	if obj, _ := room.ObjectManager.GetObject("arrow"); obj != nil {
		t.Error("the caught arrow is still in the room")
	}
	assertStats(t, room, "victim", PlayerStats{})
	assertStats(t, room, "killer", PlayerStats{})
}
