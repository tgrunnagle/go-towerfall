package server

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

const shieldGrace = 500 * time.Millisecond

func giveShield(t *testing.T, room *GameRoom, id string) {
	t.Helper()
	roomPlayer(t, room, id).SetState(constants.StateEffects, map[string]float64{constants.ItemKindShield: 0})
}

func assertShield(t *testing.T, room *GameRoom, id string, want bool) {
	t.Helper()
	effects := roomPlayer(t, room, id).GetState()[constants.StateEffects].(map[string]float64)
	if end, got := effects[constants.ItemKindShield]; got != want || end != 0 {
		t.Errorf("%s has effects %v, want a shield without an end: %v", id, effects, want)
	}
}

// popsIn returns the data of the shield pops in an update.
func popsIn(update *types.GameUpdate) []map[string]interface{} {
	var pops []map[string]interface{}
	for _, event := range update.Events {
		if event.Type == game_objects.EventShieldPopped {
			pops = append(pops, event.Data)
		}
	}
	return pops
}

// deadlyHits are the ways to kill a player. Each sets up a hit on the victim at (x, y) in the
// next tick, by the killer unless it is the victim's own blast.
var deadlyHits = []struct {
	name string
	x, y float64
	// wantLanded is the number of arrows that lie in the room after a hit that kills nobody
	wantLanded int
	setUp      func(t *testing.T, room *GameRoom)
}{
	{name: "arrow", x: openX, y: openY, wantLanded: 1, setUp: func(t *testing.T, room *GameRoom) {
		t.Helper()
		placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
		placeArrow(room, "arrow", roomPlayer(t, room, "killer"), openX-35, openY, false)
	}},
	{name: "stomp", x: openX, y: groundY, setUp: func(t *testing.T, room *GameRoom) {
		t.Helper()
		startStomp(t, room,
			stompPlayer{id: "killer", x: openX, y: groundY - 41, dy: fastestFall},
			stompPlayer{id: "victim", x: openX, y: groundY})
	}},
	{name: "blast", x: openX + 50, y: groundY, wantLanded: 1, setUp: func(t *testing.T, room *GameRoom) {
		t.Helper()
		placePlayer(room, roomPlayer(t, room, "victim"), openX+50, groundY)
		dropBombArrow(t, room)
	}},
	{name: "own blast", x: openX + 50, y: groundY, wantLanded: 1, setUp: func(t *testing.T, room *GameRoom) {
		t.Helper()
		placePlayer(room, roomPlayer(t, room, "victim"), openX+50, groundY)
		dropArrowOf(t, room, "bomb", "victim", constants.ItemKindBomb, openX)
	}},
}

func TestShield_AbsorbsOneDeath(t *testing.T) {
	t.Parallel()
	for _, hit := range deadlyHits {
		for name, arrows := range map[string]int{"with arrows": constants.PlayerStartingArrows, "without arrows": 0} {
			t.Run(hit.name+", "+name, func(t *testing.T) {
				t.Parallel()
				room, clock := newManualClockRoom(t, nil)
				victim := roomPlayer(t, room, "victim")
				victim.SetState(constants.StateArrowCount, arrows)
				giveShield(t, room, "victim")
				hit.setUp(t, room)

				update := tickUpdate(t, room, clock)

				pops := popsIn(update)
				if len(pops) != 1 {
					t.Fatalf("%d pops, want 1", len(pops))
				}
				x, y := playerXY(t, victim)
				if pop := pops[0]; pop["objectID"] != "victim" || pop["x"] != x || pop["y"] != y {
					t.Errorf("pop %v, want one of the victim at (%v, %v)", pop, x, y)
				}
				if deaths := deathsInUpdate(update); len(deaths) != 0 || playerDead(t, victim) {
					t.Errorf("deaths = %v, victim dead = %v, want nobody dead", deaths, playerDead(t, victim))
				}
				// A standing player stays in place; one in the air falls on a little
				if x != hit.x || y < hit.y || y > hit.y+1 {
					t.Errorf("the victim is at (%v, %v), want it where it was, (%v, %v)", x, y, hit.x, hit.y)
				}
				assertShield(t, room, "victim", false)
				if state := update.ObjectStates["victim"]; state == nil || len(state[constants.StateEffects].(map[string]float64)) != 0 {
					t.Errorf("the update has state %v for the victim, want one without a shield", state)
				}
				if got := storedArrowCount(t, victim); got != arrows {
					t.Errorf("the victim has %d arrows, want %d", got, arrows)
				}
				for _, id := range []string{"killer", "victim"} {
					assertStats(t, room, id, PlayerStats{})
				}
				if flying, landed := usableArrows(room); flying != 0 || landed != hit.wantLanded {
					t.Errorf("%d arrows flying and %d landed, want 0 and %d", flying, landed, hit.wantLanded)
				}
				if hit.name == "stomp" {
					assertVelocity(t, room, "killer", 0, bounceDy)
				}
			})
		}
	}
}

// shieldPopped is a room where an arrow has just popped the victim's shield.
func shieldPopped(t *testing.T) (*GameRoom, *simclock.ManualClock) {
	t.Helper()
	room, clock := newManualClockRoom(t, nil)
	giveShield(t, room, "victim")
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	placeArrow(room, "first", roomPlayer(t, room, "killer"), openX-35, openY, false)
	if pops := popsIn(tickUpdate(t, room, clock)); len(pops) != 1 {
		t.Fatalf("%d pops, want 1", len(pops))
	}
	return room, clock
}

func TestShield_InGrace_NothingKills(t *testing.T) {
	t.Parallel()
	for _, hit := range deadlyHits {
		for name, hasNewShield := range map[string]bool{"without a shield": false, "with a new shield": true} {
			t.Run(hit.name+", "+name, func(t *testing.T) {
				t.Parallel()
				room, clock := shieldPopped(t)
				if hasNewShield {
					giveShield(t, room, "victim")
				}
				clock.Advance(shieldGrace - testTickInterval)
				hit.setUp(t, room)

				update := tickUpdate(t, room, clock)

				if deaths, pops := deathsInUpdate(update), popsIn(update); len(deaths) != 0 || len(pops) != 0 {
					t.Errorf("deaths = %v and pops = %v, want none", deaths, pops)
				}
				assertShield(t, room, "victim", hasNewShield)
				assertStats(t, room, "killer", PlayerStats{})
				// One more lies there since the first hit
				if flying, landed := usableArrows(room); flying != 0 || landed != hit.wantLanded+1 {
					t.Errorf("%d arrows flying and %d landed, want 0 and %d", flying, landed, hit.wantLanded+1)
				}
				if hit.name == "stomp" {
					assertVelocity(t, room, "killer", 0, bounceDy)
				}
			})
		}
	}
}

func TestShield_AfterGrace_Dies(t *testing.T) {
	t.Parallel()
	for _, hit := range deadlyHits {
		t.Run(hit.name, func(t *testing.T) {
			t.Parallel()
			room, clock := shieldPopped(t)
			clock.Advance(shieldGrace)
			hit.setUp(t, room)

			update := tickUpdate(t, room, clock)

			if deaths, pops := deathsInUpdate(update), popsIn(update); deaths["victim"] != 1 || len(pops) != 0 {
				t.Errorf("deaths = %v and pops = %v, want one death and no pop", deaths, pops)
			}
		})
	}
}

func TestShield_BombArrow_SurvivesHitAndBlast(t *testing.T) {
	t.Parallel()
	for name, arrowFirst := range map[string]bool{"players first": false, "arrow first": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			room.RemovePlayer("victim")
			addArrow := func() {
				placeArrow(room, "bomb", roomPlayer(t, room, "killer"), openX-35, openY, false)
				storedArrow(t, room, "bomb").SetState(constants.StateKind, constants.ItemKindBomb)
			}
			if arrowFirst {
				addArrow()
			}
			victim := joinAt(t, room, "victim", openX, openY)
			giveShield(t, room, "victim")
			joinAt(t, room, "near", openX+79, openY)
			if !arrowFirst {
				addArrow()
			}

			update := tickUpdate(t, room, clock)

			assertExplosion(t, update, openX, openY)
			if pops := popsIn(update); len(pops) != 1 {
				t.Errorf("%d pops, want 1", len(pops))
			}
			if deaths := deathsInUpdate(update); len(deaths) != 1 || deaths["near"] != 1 || playerDead(t, victim) {
				t.Errorf("deaths = %v, want only the player beside the victim dead", deaths)
			}
			assertStats(t, room, "killer", PlayerStats{Kills: 1})
			// One for the bomb arrow, and the one that the other player dropped
			if flying, landed := usableArrows(room); flying != 0 || landed != 2 {
				t.Errorf("%d arrows flying and %d landed, want 0 and 2", flying, landed)
			}
			for _, obj := range room.ObjectManager.GetAllObjects() {
				if arrow, ok := obj.(*game_objects.ArrowGameObject); ok && arrowKind(arrow) != "" {
					t.Errorf("an arrow still has kind %v", arrowKind(arrow))
				}
			}
		})
	}
}

// The middle one of three lands on the lower one while the upper one lands on it.
func TestShield_StompedStomper_Bounces(t *testing.T) {
	t.Parallel()
	room, tick := newStompRoom(t, nil)
	players := []stompPlayer{
		{id: "upper", x: openX, y: groundY - 87, dy: fastestFall},
		{id: "middle", x: openX, y: groundY - 41, dy: 300},
		{id: "lower", x: openX, y: groundY},
	}
	for _, p := range players {
		joinAt(t, room, p.id, p.x, p.y)
	}
	giveShield(t, room, "middle")
	startStomp(t, room, players...)

	if deaths := deathsIn(t, tick()); len(deaths) != 1 || deaths["lower"] != "middle" {
		t.Errorf("deaths = %v, want the lower one killed by the middle one", deaths)
	}
	assertShield(t, room, "middle", false)
	assertStats(t, room, "upper", PlayerStats{})
	assertStats(t, room, "middle", stompStats(1))
	assertVelocity(t, room, "upper", 0, bounceDy)
	assertVelocity(t, room, "middle", 0, bounceDy)
}

func TestShield_CatchGoesFirst(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	victim := roomPlayer(t, room, "victim")
	victim.SetState(constants.StateArrowCount, 1)
	giveShield(t, room, "victim")
	deadlyHits[0].setUp(t, room)
	click(room, "victim", 2, true, openX, openY)

	update := tickUpdate(t, room, clock)

	if pops, deaths := popsIn(update), deathsInUpdate(update); len(pops) != 0 || len(deaths) != 0 {
		t.Errorf("pops = %v and deaths = %v, want none", pops, deaths)
	}
	assertShield(t, room, "victim", true)
	assertStats(t, room, "victim", PlayerStats{ActionCounts: game_objects.ActionCounts{Catches: 1}})
	if got := storedArrowCount(t, victim); got != 2 {
		t.Errorf("the victim has %d arrows, want 2", got)
	}
}

func TestShield_Reset_EndsGrace(t *testing.T) {
	t.Parallel()
	room, clock := shieldPopped(t)
	room.Reset()
	deadlyHits[0].setUp(t, room)
	if deaths := deathsInUpdate(tickUpdate(t, room, clock)); deaths["victim"] != 1 {
		t.Errorf("deaths = %v, want the victim dead", deaths)
	}
}

func TestShield_Item_TakenOnceAndLasts(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindShield))
	// It could land on the victim during the long waits, and pop the shield
	room.RemovePlayer("killer")
	victim := roomPlayer(t, room, "victim")
	victim.SetState(constants.StateItem, constants.ItemKindBomb)
	// take puts the victim on the next item of the room
	take := func() *game_objects.ItemGameObject {
		t.Helper()
		expectNextItem(t, room, clock, 10*time.Second)
		item := onlyItem(t, room)
		if item.Kind() != constants.ItemKindShield {
			t.Fatalf("a %q dropped, want a shield", item.Kind())
		}
		x, y := itemXY(t, item)
		placePlayer(room, victim, x, y)
		runTicks(room, clock, testTickInterval)
		return item
	}

	if item := take(); !item.Taken() {
		t.Error("the victim did not take the shield")
	}
	assertShield(t, room, "victim", true)
	assertHolds(t, room, "victim", constants.ItemKindBomb)

	// 10 s later it still has it, and walks over another one
	if item := take(); item.Taken() || onlyItem(t, room) != item {
		t.Error("the holder of a shield took another one")
	}
	assertShield(t, room, "victim", true)
}
