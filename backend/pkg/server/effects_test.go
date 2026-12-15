package server

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

const featherBootsTime = 8 * time.Second

// placeBoots puts feather boots where the player is, which takes them in the next tick.
func placeBoots(t *testing.T, room *GameRoom, id string) *game_objects.ItemGameObject {
	t.Helper()
	x, y := playerXY(t, roomPlayer(t, room, id))
	item := game_objects.NewItemGameObject("boots", constants.ItemKindFeatherBoots, x, y)
	room.addObject(item)
	return item
}

// bootsEnd returns the sim time in ms at which the player's feather boots end, if it has any.
func bootsEnd(t *testing.T, room *GameRoom, id string) (float64, bool) {
	t.Helper()
	end, worn := roomPlayer(t, room, id).GetState()[constants.StateEffects].(map[string]float64)[constants.ItemKindFeatherBoots]
	return end, worn
}

func TestTimedEffect_RestartAndClear(t *testing.T) {
	t.Parallel()

	t.Run("a second one starts the time again", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		victim := roomPlayer(t, room, "victim")
		// Beside a shield, which has no end, and a held item
		giveShield(t, room, "victim")
		victim.SetState(constants.StateItem, constants.ItemKindBomb)

		for _, wait := range []time.Duration{0, 5 * time.Second, featherBootsTime - testTickInterval, 2 * featherBootsTime} {
			runTicks(room, clock, wait)
			// Somewhere new, so that nothing in the room gets in the way
			placePlayer(room, victim, openX, openY)
			item := placeBoots(t, room, "victim")
			update := tickUpdate(t, room, clock)

			if !item.Taken() {
				t.Fatalf("the victim did not take the boots after %v", wait)
			}
			want := float64((clock.Now().UnixMilli()) + featherBootsTime.Milliseconds())
			if end, worn := bootsEnd(t, room, "victim"); !worn || end != want {
				t.Errorf("boots end at %v (worn: %v), want %v", end, worn, want)
			}
			if sent := update.ObjectStates["victim"][constants.StateEffects].(map[string]float64); sent[constants.ItemKindFeatherBoots] != want {
				t.Errorf("the update has effects %v, want the boots' end %v", sent, want)
			}
			assertHolds(t, room, "victim", constants.ItemKindBomb)
		}

		// The last ones end after 8 s, and the tick that ends them says so
		runTicks(room, clock, featherBootsTime-testTickInterval)
		if _, worn := bootsEnd(t, room, "victim"); !worn {
			t.Error("the boots ended early")
		}
		update := tickUpdate(t, room, clock)
		sent := update.ObjectStates["victim"][constants.StateEffects].(map[string]float64)
		if _, hasBoots := sent[constants.ItemKindFeatherBoots]; hasBoots {
			t.Errorf("the update has effects %v, want no boots", sent)
		}
		if _, hasShield := sent[constants.ItemKindShield]; !hasShield {
			t.Errorf("the update has effects %v, want the shield kept", sent)
		}
	})

	match := []RoomOption{WithRounds(3)}
	for name, tt := range map[string]struct {
		opts []RoomOption
		end  func(m *matchTest)
	}{
		"death": {opts: match, end: func(m *matchTest) { m.kill("killer", "victim") }},
		"reset": {end: func(m *matchTest) { m.room.Reset() }},
		"new round": {opts: match, end: func(m *matchTest) {
			m.kill("victim", "killer")
			runTicks(m.room, m.clock, 2*time.Second)
			m.assertPhase(types.MatchPhasePlaying, 2)
		}},
	} {
		t.Run(name+" ends it", func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, tt.opts...)
			// The first tick starts a match, which resets the players
			runTicks(room, clock, testTickInterval)
			placeBoots(t, room, "victim")
			runTicks(room, clock, testTickInterval)
			if _, worn := bootsEnd(t, room, "victim"); !worn {
				t.Fatal("the victim has no boots")
			}

			tt.end(&matchTest{t: t, room: room, clock: clock})

			if _, worn := bootsEnd(t, room, "victim"); worn {
				t.Error("the victim still has the boots")
			}
		})
	}
}

func TestItemDrops_FeatherBoots_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindFeatherBoots))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	if _, worn := bootsEnd(t, room, "victim"); !worn {
		t.Error("the victim has no boots")
	}
	assertHolds(t, room, "victim", "")
}
