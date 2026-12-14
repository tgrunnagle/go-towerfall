package server

import (
	"math"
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
				state := update.ObjectStates["victim"]
				x, y := event.Data["x"].(float64), event.Data["y"].(float64)
				playerX, playerY := state[constants.StateX].(float64), state[constants.StateY].(float64)
				if distance := math.Hypot(x-playerX, y-playerY); distance > constants.PlayerRadius+1 {
					t.Errorf("caught at (%v, %v), %v px from the player, want a point that touches it", x, y, distance)
				}
				if state[constants.StateArrowCount] != 3 {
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
	assertStats(t, room, "victim", PlayerStats{ActionCounts: game_objects.ActionCounts{Catches: 1}})
	assertStats(t, room, "killer", PlayerStats{})
}

// The catcher takes over the item of the arrow it catches, of any kind, if its slot is empty.
func TestCatch_FullSlot_KeepsOwnItem(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct{ holds, caught, want string }{
		"full slot":                     {holds: "other", caught: constants.ItemKindBomb, want: "other"},
		"full slot, ordinary arrow":     {holds: "other", caught: "", want: "other"},
		"empty slot, another kind":      {holds: "", caught: "other", want: "other"},
		"empty slot, an ordinary arrow": {holds: "", caught: "", want: ""},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			catcher := roomPlayer(t, room, "victim")
			placePlayer(room, catcher, openX, openY)
			catcher.SetState(constants.StateItem, tt.holds)
			placeArrow(room, "arrow", roomPlayer(t, room, "killer"), openX-35, openY, false)
			storedArrow(t, room, "arrow").SetState(constants.StateKind, tt.caught)
			click(room, "victim", 2, true, openX, openY)

			runTicks(room, clock, 5*testTickInterval)
			assertStats(t, room, "victim", PlayerStats{ActionCounts: game_objects.ActionCounts{Catches: 1}})
			assertHolds(t, room, "victim", tt.want)
			if obj, _ := room.ObjectManager.GetObject("arrow"); obj != nil {
				t.Error("the caught arrow is still in the room")
			}
		})
	}
}
