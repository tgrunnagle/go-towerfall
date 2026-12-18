package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// Where a player rests on the ground around a mine from landMine
const besideMineY = 540.0

// besideMine returns the x at which a player that rests on the ground is so many px from a
// mine from landMine.
func besideMine(distance float64) float64 {
	return openX + math.Sqrt(distance*distance-(bombLandY-besideMineY)*(bombLandY-besideMineY))
}

// landMine makes an arrow of the killer land as a mine at (openX, bombLandY), in one tick.
func landMine(t *testing.T, room *GameRoom, clock *simclock.ManualClock) *game_objects.ArrowGameObject {
	t.Helper()
	dropArrowOf(t, room, "mine", "killer", constants.ItemKindMine, openX)
	arrow := storedArrow(t, room, "mine")
	tickUpdate(t, room, clock)
	assertMine(t, arrow.GetState(), false)
	return arrow
}

// assertMine checks that an arrow's state is that of a mine, armed or not.
func assertMine(t *testing.T, state map[string]interface{}, armed bool) {
	t.Helper()
	if state[constants.StateKind] != constants.ItemKindMine || state[constants.StateArrowGrounded] != true ||
		state[constants.StateArmed] != armed {
		t.Fatalf("the arrow has state %v, want a mine with armed = %v", state, armed)
	}
}

// assertOrdinaryLanded checks that an arrow's state is that of an ordinary landed arrow.
func assertOrdinaryLanded(t *testing.T, state map[string]interface{}) {
	t.Helper()
	if state[constants.StateKind] != "" || state[constants.StateArrowGrounded] != true || state[constants.StateArmed] != false {
		t.Errorf("the arrow has state %v, want an ordinary landed one", state)
	}
}

// quietTicks runs ticks for d of sim time and fails the test if anything explodes or
// anybody dies.
func quietTicks(t *testing.T, room *GameRoom, clock *simclock.ManualClock, d time.Duration) *types.GameUpdate {
	t.Helper()
	var update *types.GameUpdate
	for elapsed := time.Duration(0); elapsed < d; elapsed += testTickInterval {
		update = tickUpdate(t, room, clock)
		if len(explosionsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
			t.Fatalf("an explosion or a death %v into the wait", elapsed+testTickInterval)
		}
	}
	return update
}

func TestMine_ArmsThenExplodes(t *testing.T) {
	t.Parallel()

	t.Run("player waiting at it", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		victim := roomPlayer(t, room, "victim")
		placePlayer(room, victim, besideMine(49), besideMineY)
		arrow := landMine(t, room, clock)

		quietTicks(t, room, clock, time.Second-testTickInterval)
		assertMine(t, arrow.GetState(), false)
		update := tickUpdate(t, room, clock)

		assertExplosion(t, update, openX, bombLandY)
		assertOrdinaryLanded(t, update.ObjectStates["mine"])
		assertStats(t, room, "killer", PlayerStats{Kills: 1})
		assertStats(t, room, "victim", PlayerStats{Deaths: 1})
		// The mine and the arrow the victim dropped
		if flying, grounded := usableArrows(room); flying != 0 || grounded != 2 {
			t.Errorf("%d arrows flying and %d landed, want 0 and 2", flying, grounded)
		}

		// Only once
		comer := joinAt(t, room, "comer", openX, 100)
		comer.SetState(constants.StateArrowCount, 0)
		placePlayer(room, comer, besideMine(49), besideMineY)
		quietTicks(t, room, clock, 2*time.Second)
		placePlayer(room, comer, openX, besideMineY)
		quietTicks(t, room, clock, testTickInterval)
		if got := storedArrowCount(t, comer); got == 0 {
			t.Error("nobody can pick up the mine that exploded")
		}
	})

	t.Run("players coming near", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		victim := roomPlayer(t, room, "victim")
		landMine(t, room, clock)
		// In reach of the blast, but not near enough to set it off
		placePlayer(room, victim, besideMine(51), besideMineY)

		// ResolveBlasts arms the mine, not the arrow's own tick handler, so check that the update has it
		assertMine(t, quietTicks(t, room, clock, time.Second).ObjectStates["mine"], true)
		if state, sent := quietTicks(t, room, clock, 5*time.Second).ObjectStates["mine"]; sent {
			t.Errorf("state %v is sent for a mine that did not change", state)
		}

		// A dead player does not set it off
		dead := joinAt(t, room, "dead", besideMine(30), besideMineY)
		dead.SetState(constants.StateDead, true)
		quietTicks(t, room, clock, time.Second)

		joinAt(t, room, "comer", besideMine(49), besideMineY)
		update := tickUpdate(t, room, clock)

		assertExplosion(t, update, openX, bombLandY)
		if deaths := deathsInUpdate(update); len(deaths) != 2 || deaths["comer"] != 1 || deaths["victim"] != 1 {
			t.Errorf("deaths = %v, want one each of comer and victim", deaths)
		}
		assertStats(t, room, "killer", PlayerStats{Kills: 2})
	})
}

func TestMine_OwnerDies_NoKillCredit(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	killer := roomPlayer(t, room, "killer")
	landMine(t, room, clock)
	placePlayer(room, roomPlayer(t, room, "victim"), besideMine(70), besideMineY)
	quietTicks(t, room, clock, time.Second)
	placePlayer(room, killer, besideMine(40), besideMineY)

	update := tickUpdate(t, room, clock)

	assertExplosion(t, update, openX, bombLandY)
	if deaths := deathsInUpdate(update); len(deaths) != 2 || deaths["killer"] != 1 || deaths["victim"] != 1 {
		t.Errorf("deaths = %v, want one each", deaths)
	}
	// A kill for the other one only
	assertStats(t, room, "killer", PlayerStats{Kills: 1, Deaths: 1, SelfKills: 1})
	assertStats(t, room, "victim", PlayerStats{Deaths: 1})
}

func TestMine_Expires_OrdinaryArrow(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	victim := roomPlayer(t, room, "victim")
	victim.SetState(constants.StateArrowCount, 1)
	arrow := landMine(t, room, clock)

	// On the mine before it is armed, where an ordinary arrow would be picked up
	placePlayer(room, victim, openX, besideMineY)
	quietTicks(t, room, clock, 500*time.Millisecond)
	if got := storedArrowCount(t, victim); got != 1 {
		t.Fatalf("the player on the mine has %d arrows, want 1: it picked up the mine", got)
	}
	placePlayer(room, victim, besideMine(200), besideMineY)

	quietTicks(t, room, clock, 29500*time.Millisecond-testTickInterval)
	assertMine(t, arrow.GetState(), true)
	assertOrdinaryLanded(t, quietTicks(t, room, clock, testTickInterval).ObjectStates["mine"])

	placePlayer(room, victim, openX, besideMineY)
	quietTicks(t, room, clock, testTickInterval)
	if got := storedArrowCount(t, victim); got != 2 {
		t.Errorf("the player on the expired mine has %d arrows, want 2", got)
	}
}

func TestMine_Expired_LiesAsLongAsALandedArrow(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "victim"), besideMine(200), besideMineY)
	arrow := landMine(t, room, clock)

	runTicks(room, clock, 30*time.Second+landedLifetime-testTickInterval)
	if !inRoom(room, arrow) {
		t.Fatal("the arrow vanished early")
	}
	runTicks(room, clock, testTickInterval)
	if inRoom(room, arrow) {
		t.Error("the arrow is still there")
	}
}

func TestMineArrow_HitsPlayer_LeavesNoMine(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
	joinAt(t, room, "near", openX+45, openY)
	placeArrow(room, "mine", roomPlayer(t, room, "killer"), openX-35, openY, false)
	storedArrow(t, room, "mine").SetState(constants.StateKind, constants.ItemKindMine)

	update := tickUpdate(t, room, clock)

	if deaths := deathsInUpdate(update); len(explosionsIn(update)) != 0 || len(deaths) != 1 || deaths["victim"] != 1 {
		t.Errorf("%d explosions and deaths %v, want none and one of the victim", len(explosionsIn(update)), deaths)
	}
	assertStats(t, room, "killer", PlayerStats{Kills: 1})
	quietTicks(t, room, clock, 2*time.Second)
	if obj, _ := room.ObjectManager.GetObject("mine"); obj != nil {
		t.Error("the arrow that hit is still in the room")
	}
}

func TestMineArrow_FromItem_FiredAndCaught(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	killer, catcher := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")
	placePlayer(room, killer, openX, openY)
	placePlayer(room, catcher, openX+60, openY)
	room.addObject(game_objects.NewItemGameObject("item", constants.ItemKindMine, openX, openY))
	quietTicks(t, room, clock, testTickInterval)
	assertHolds(t, room, "killer", constants.ItemKindMine)

	arrow := shoot(t, room, "killer", openX+100, openY)
	if kind := arrowKind(arrow); kind != constants.ItemKindMine {
		t.Fatalf("the arrow has kind %q, want a mine arrow", kind)
	}
	assertHolds(t, room, "killer", "")
	click(room, "victim", 2, true, openX, openY)
	quietTicks(t, room, clock, 140*time.Millisecond)
	assertHolds(t, room, "victim", constants.ItemKindMine)
}

func TestMine_ResetOrNewRound_Removed(t *testing.T) {
	t.Parallel()
	for name, restart := range map[string]func(room *GameRoom){
		"reset": (*GameRoom).Reset,
		"new round": func(room *GameRoom) {
			room.simLock.Lock()
			defer room.simLock.Unlock()
			room.startRound(room.clock.Now())
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, WithRounds(3))
			landMine(t, room, clock)
			quietTicks(t, room, clock, time.Second)

			restart(room)

			if flying, grounded := usableArrows(room); flying != 0 || grounded != 0 {
				t.Errorf("%d arrows flying and %d landed, want none", flying, grounded)
			}
			placePlayer(room, roomPlayer(t, room, "victim"), besideMine(30), besideMineY)
			quietTicks(t, room, clock, time.Second)
		})
	}
}

func TestMine_OccupiesSpawnLocation(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		kind     string
		grounded bool
		occupies bool
	}{
		"mine":                 {kind: constants.ItemKindMine, grounded: true, occupies: true},
		"mine arrow in flight": {kind: constants.ItemKindMine},
		"ordinary arrow":       {grounded: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, _ := newManualClockRoom(t, nil, WithSeed(1))
			killer := roomPlayer(t, room, "killer")
			placePlayer(room, killer, openX, openY)
			placePlayer(room, roomPlayer(t, room, "victim"), openX, openY)
			mined := *room.currentMap().GetRespawnLocations()[0]
			placeArrow(room, "arrow", killer, mined.X+60, mined.Y+80, tt.grounded)
			storedArrow(t, room, "arrow").SetState(constants.StateKind, tt.kind)

			spawns := 0
			for range spawnTestSeeds {
				addPlayer(t, room, "joiner")
				if playerSpawn(t, room, "joiner") == mined {
					spawns++
				}
				room.RemovePlayer("joiner")
			}
			if (spawns == 0) != tt.occupies {
				t.Errorf("%d of %d joins spawned at the location by the arrow, want it occupied = %v", spawns, spawnTestSeeds, tt.occupies)
			}
		})
	}
}

func TestMine_Shield_SavesFromBlast(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	victim := roomPlayer(t, room, "victim")
	giveShield(t, room, "victim")
	landMine(t, room, clock)
	quietTicks(t, room, clock, time.Second)
	placePlayer(room, victim, besideMine(49), besideMineY)

	update := tickUpdate(t, room, clock)

	assertExplosion(t, update, openX, bombLandY)
	assertOrdinaryLanded(t, update.ObjectStates["mine"])
	if playerDead(t, victim) || len(deathsInUpdate(update)) != 0 {
		t.Error("the shield did not save the player")
	}
	assertStats(t, room, "killer", PlayerStats{})
	// The mine is used up, so the player without its shield is safe there
	quietTicks(t, room, clock, 2*time.Second)
}
