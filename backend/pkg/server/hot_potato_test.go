package server

import (
	"fmt"
	"maps"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

const potatoFuse = 6 * time.Second

// potatoRoom is a room whose players hover where at has them.
type potatoRoom struct {
	*GameRoom
	clock *simclock.ManualClock
	at    map[string][2]float64
	// takenAt is when the last hot potato was taken
	takenAt time.Time
}

// newPotatoRoom builds a potatoRoom in which the holder, at (openX, openY), has just taken a hot
// potato. The others are far from it and from each other, at its height, so that a move to it is
// no stomp.
func newPotatoRoom(t *testing.T, opts ...RoomOption) *potatoRoom {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, opts...)
	r := &potatoRoom{GameRoom: room, clock: clock, at: map[string][2]float64{"killer": {60, openY}, "victim": {740, openY}}}
	r.join(t, "holder", openX, openY)
	r.givePotato(t, "holder")
	return r
}

func (r *potatoRoom) join(t *testing.T, id string, x, y float64) {
	t.Helper()
	joinAt(t, r.GameRoom, id, x, y)
	r.at[id] = [2]float64{x, y}
}

// givePotato puts a hot potato where the player is, and runs the tick that takes it.
func (r *potatoRoom) givePotato(t *testing.T, id string) {
	t.Helper()
	item := game_objects.NewItemGameObject("potato", constants.ItemKindHotPotato, r.at[id][0], r.at[id][1])
	r.addObject(item)
	r.tick(t)
	if !item.Taken() {
		t.Fatalf("%s did not take the hot potato", id)
	}
	r.takenAt = r.clock.Now()
}

// tick runs one tick, with every player where at has it, and returns its update.
func (r *potatoRoom) tick(t *testing.T) *types.GameUpdate {
	t.Helper()
	for id, at := range r.at {
		placePlayer(r.GameRoom, roomPlayer(t, r.GameRoom, id), at[0], at[1])
	}
	return tickUpdate(t, r.GameRoom, r.clock)
}

// runUntil runs ticks until the sim time is d after the potato was taken, and returns the last
// update. Nothing may explode before that one.
func (r *potatoRoom) runUntil(t *testing.T, d time.Duration) *types.GameUpdate {
	t.Helper()
	var update *types.GameUpdate
	for r.clock.Now().Before(r.takenAt.Add(d)) {
		if update != nil && len(explosionsIn(update)) != 0 {
			t.Fatalf("an explosion %v after the potato was taken, want none before %v", r.clock.Now().Sub(r.takenAt), d)
		}
		update = r.tick(t)
	}
	return update
}

// touch puts a player beside another one, in touch with it.
func (r *potatoRoom) touch(id, other string) {
	r.at[id] = [2]float64{r.at[other][0] + contactPx - 1, r.at[other][1]}
}

// assertHolders checks who has a hot potato, in the state that clients get, with the fuse that
// burns since it was taken.
func (r *potatoRoom) assertHolders(t *testing.T, want ...string) {
	t.Helper()
	got := make(map[string]float64)
	for id := range r.at {
		if end, holds := roomPlayer(t, r.GameRoom, id).GetState()[constants.StateEffects].(map[string]float64)[constants.ItemKindHotPotato]; holds {
			got[id] = end
		}
	}
	wanted := make(map[string]float64)
	for _, id := range want {
		wanted[id] = float64(r.takenAt.Add(potatoFuse).UnixMilli())
	}
	if !maps.Equal(got, wanted) {
		t.Fatalf("%v after it was taken the potatoes are %v, want %v", r.clock.Now().Sub(r.takenAt), got, wanted)
	}
}

func (r *potatoRoom) assertKills(t *testing.T, want map[string]PlayerStats) {
	t.Helper()
	for id := range r.at {
		assertStats(t, r.GameRoom, id, want[id])
	}
}

func TestHotPotato_PassesOnTouch(t *testing.T) {
	t.Parallel()

	t.Run("to the player touched, with the fuse burning on, and not straight back", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.runUntil(t, 2*time.Second)
		r.assertHolders(t, "holder")

		r.touch("victim", "holder")
		update := r.tick(t)
		r.assertHolders(t, "victim")
		for _, id := range []string{"holder", "victim"} {
			if update.ObjectStates[id] == nil {
				t.Errorf("the update of the pass has no state for %s", id)
			}
		}
		passedAt := r.clock.Now()

		// They stay in touch
		for r.clock.Now().Sub(passedAt) < 500*time.Millisecond-testTickInterval {
			r.tick(t)
			r.assertHolders(t, "victim")
		}
		r.tick(t)
		r.assertHolders(t, "holder")

		update = r.runUntil(t, potatoFuse)
		if len(explosionsIn(update)) != 1 {
			t.Errorf("%d explosions 6 s after the potato was taken, want 1", len(explosionsIn(update)))
		}
	})

	t.Run("no touch", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.at["victim"] = [2]float64{openX + contactPx, openY}
		r.tick(t)
		r.assertHolders(t, "holder")
	})

	t.Run("on at once to a third player", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.touch("victim", "holder")
		r.touch("killer", "victim")
		r.tick(t)
		r.assertHolders(t, "victim")
		r.tick(t)
		r.assertHolders(t, "killer")
		// The only one it touches has just passed it on
		r.tick(t)
		r.assertHolders(t, "killer")
	})

	t.Run("to the nearest of two", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.at["killer"] = [2]float64{openX - 30, openY}
		r.at["victim"] = [2]float64{openX + 20, openY}
		r.tick(t)
		r.assertHolders(t, "victim")
	})

	t.Run("not to a dead player", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.touch("victim", "holder")
		roomPlayer(t, r.GameRoom, "victim").SetState(constants.StateDead, true)
		r.tick(t)
		r.assertHolders(t, "holder")
	})

	t.Run("not to a player that has one", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		room, first := r.GameRoom, r.takenAt
		r.givePotato(t, "victim")
		r.touch("victim", "holder")
		r.tick(t)
		for id, taken := range map[string]time.Time{"holder": first, "victim": r.takenAt} {
			if got, want := potatoEnd(t, room, id), float64(taken.Add(potatoFuse).UnixMilli()); got != want {
				t.Errorf("the potato of %s explodes at %v, want its own, at %v", id, got, want)
			}
		}
	})
}

// potatoEnd returns when the hot potato of a player explodes, in the state that clients get.
func potatoEnd(t *testing.T, room *GameRoom, id string) float64 {
	t.Helper()
	return roomPlayer(t, room, id).GetState()[constants.StateEffects].(map[string]float64)[constants.ItemKindHotPotato]
}

// A player that the holder stomps is dead before the touch counts, and one that the shield saves
// from it is not.
func TestHotPotato_Stomp_GoesFirst(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		shield     bool
		wantHolder string
	}{
		"the victim dies":           {wantHolder: "holder"},
		"a shield saves the victim": {shield: true, wantHolder: "victim"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			r := newPotatoRoom(t)
			if tt.shield {
				giveShield(t, r.GameRoom, "victim")
			}
			// startStomp runs a tick in which no time passes, and the two do not touch yet
			startStomp(t, r.GameRoom,
				stompPlayer{id: "holder", x: openX, y: groundY - 41, dy: fastestFall},
				stompPlayer{id: "victim", x: openX, y: groundY})

			tickUpdate(t, r.GameRoom, r.clock)

			if dead := playerDead(t, roomPlayer(t, r.GameRoom, "victim")); dead == tt.shield {
				t.Fatalf("the victim's death: %v, want %v", dead, !tt.shield)
			}
			r.assertHolders(t, tt.wantHolder)
		})
	}
}

func TestHotPotato_Explodes_CreditsPasser(t *testing.T) {
	t.Parallel()
	const reach = 80.0

	t.Run("passed on", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.touch("victim", "holder")
		r.tick(t)
		r.assertHolders(t, "victim")
		r.at["holder"] = [2]float64{100, 400}
		x, y := r.at["victim"][0], r.at["victim"][1]
		r.at["killer"] = [2]float64{x - 79, y}
		r.join(t, "bystander", x+81, y)

		update := r.runUntil(t, potatoFuse)

		assertExplosion(t, update, x, y)
		if deaths := deathsInUpdate(update); !maps.Equal(deaths, map[string]int{"victim": 1, "killer": 1}) {
			t.Errorf("deaths = %v, want the victim and the killer, who is in reach", deaths)
		}
		r.assertKills(t, map[string]PlayerStats{"holder": {Kills: 2}, "victim": {Deaths: 1}, "killer": {Deaths: 1}})
		r.assertHolders(t)
	})

	t.Run("passed on twice", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.touch("victim", "holder")
		r.tick(t)
		r.at["holder"] = [2]float64{100, 400}
		r.touch("killer", "victim")
		r.tick(t)
		r.assertHolders(t, "killer")
		r.at["victim"] = [2]float64{700, 400}

		r.runUntil(t, potatoFuse)
		r.assertKills(t, map[string]PlayerStats{"victim": {Kills: 1}, "killer": {Deaths: 1}})
	})

	t.Run("the passer dies in it too", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		// Too late for it to come back
		r.runUntil(t, potatoFuse-200*time.Millisecond)
		r.touch("victim", "holder")

		r.runUntil(t, potatoFuse)
		r.assertKills(t, map[string]PlayerStats{"holder": {Kills: 1, Deaths: 1, SelfKills: 1}, "victim": {Deaths: 1}})
	})

	t.Run("never passed on", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.at["victim"] = [2]float64{openX, openY - reach}

		update := r.runUntil(t, potatoFuse)

		assertExplosion(t, update, openX, openY)
		r.assertKills(t, map[string]PlayerStats{"holder": {Kills: 1, Deaths: 1, SelfKills: 1}, "victim": {Deaths: 1}})
	})

	t.Run("no pass in the tick that it explodes", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.runUntil(t, potatoFuse-testTickInterval)
		r.touch("victim", "holder")

		update := r.tick(t)

		assertExplosion(t, update, openX, openY)
		r.assertKills(t, map[string]PlayerStats{"holder": {Kills: 1, Deaths: 1, SelfKills: 1}, "victim": {Deaths: 1}})
		r.assertHolders(t)
	})

	t.Run("a shield saves the holder, and the blast still happens", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.givePlayerShield(t, "holder")
		r.at["victim"] = [2]float64{openX + 60, openY}

		update := r.runUntil(t, potatoFuse)

		assertExplosion(t, update, openX, openY)
		if pops := popsIn(update); len(pops) != 1 || pops[0]["objectID"] != "holder" {
			t.Errorf("shield pops %v, want one, of the holder", pops)
		}
		r.assertKills(t, map[string]PlayerStats{
			"holder": {Kills: 1, ActionCounts: game_objects.ActionCounts{ItemPickups: 1}}, // the shield
			"victim": {Deaths: 1},
		})
		r.assertHolders(t)
		// It explodes only once
		for range 50 {
			if len(explosionsIn(r.tick(t))) != 0 {
				t.Fatal("it exploded again")
			}
		}
	})
}

// givePlayerShield makes a player take a shield where it is, besides what it has.
func (r *potatoRoom) givePlayerShield(t *testing.T, id string) {
	t.Helper()
	r.addObject(game_objects.NewItemGameObject("shield", constants.ItemKindShield, r.at[id][0], r.at[id][1]))
	r.tick(t)
	assertShield(t, r.GameRoom, id, true)
}

func TestHotPotato_HolderDies_NoBlast(t *testing.T) {
	t.Parallel()
	for _, hit := range deadlyHits {
		t.Run(hit.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			r := &potatoRoom{GameRoom: room, clock: clock, at: map[string][2]float64{"killer": {60, 60}, "victim": {openX, openY}}}
			r.givePotato(t, "victim")
			r.assertHolders(t, "victim")
			hit.setUp(t, room)

			update := tickUpdate(t, room, clock)
			if deaths := deathsInUpdate(update); deaths["victim"] != 1 {
				t.Fatalf("deaths = %v, want one of the victim", deaths)
			}
			r.assertHolders(t)
			// By then the holder has respawned
			for clock.Now().Before(r.takenAt.Add(potatoFuse + time.Second)) {
				if update := r.tick(t); len(explosionsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
					t.Fatal("the potato exploded after its holder had died")
				}
			}
		})
	}

	// A stomp in the very tick that the fuse ends
	t.Run("stomp as the fuse ends", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		r.runUntil(t, potatoFuse-testTickInterval)
		startStomp(t, r.GameRoom,
			stompPlayer{id: "killer", x: openX, y: groundY - 41, dy: fastestFall},
			stompPlayer{id: "holder", x: openX, y: groundY})

		update := tickUpdate(t, r.GameRoom, r.clock)

		if deaths := deathsInUpdate(update); !maps.Equal(deaths, map[string]int{"holder": 1}) || len(explosionsIn(update)) != 0 {
			t.Errorf("deaths %v and %d explosions, want only the holder's, and none", deaths, len(explosionsIn(update)))
		}
	})

	for name, end := range map[string]func(r *potatoRoom){
		"leaves": func(r *potatoRoom) { r.RemovePlayer("holder"); delete(r.at, "holder") },
		"reset":  func(r *potatoRoom) { r.Reset() },
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			r := newPotatoRoom(t)
			end(r)
			r.assertHolders(t)
			if update := r.runUntil(t, potatoFuse+time.Second); len(explosionsIn(update)) != 0 {
				t.Error("the potato exploded")
			}
		})
	}
}

// A holder that dies in the blast of another potato has lost its own, also if it has respawned in
// the same tick, in touch with another player.
func TestHotPotato_HolderDiesInAnothersBlast_RespawnsWithoutOne(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, &TrainingOptions{Enabled: true, DisableRespawnTimer: true})
	r := &potatoRoom{GameRoom: room, clock: clock, at: map[string][2]float64{"killer": {openX, openY}, "victim": {openX + 60, openY}}}
	// Every spawn location has a player on it, so whoever respawns touches one
	for i, location := range room.currentMap().GetRespawnLocations() {
		r.join(t, fmt.Sprintf("waiting %d", i), location.X, location.Y)
	}
	// The victim's explodes first. The killer joined before it, so the room finds it to be a
	// holder before that blast
	r.givePotato(t, "victim")
	first := r.takenAt
	r.givePotato(t, "killer")
	r.takenAt = first

	update := r.runUntil(t, potatoFuse)

	if deaths := deathsInUpdate(update); !maps.Equal(deaths, map[string]int{"killer": 1, "victim": 1}) {
		t.Fatalf("deaths = %v, want one of each holder", deaths)
	}
	x, y := playerXY(t, roomPlayer(t, room, "killer"))
	if playerDead(t, roomPlayer(t, room, "killer")) || !isRespawnLocation(room, x, y) {
		t.Fatalf("the killer is at (%v, %v), want it respawned beside a waiting player", x, y)
	}
	r.assertHolders(t)
}

// A giant touches from further away, as its circle is bigger.
func TestHotPotato_Giant_TouchesAtItsSize(t *testing.T) {
	t.Parallel()
	const twoSizes, twoGiants = giantRadius + normalRadius, 2 * giantRadius
	for name, tt := range map[string]struct {
		giants     []string
		distance   float64
		wantHolder string
	}{
		"giant holder, in touch":      {giants: []string{"holder"}, distance: twoSizes - 1, wantHolder: "victim"},
		"giant holder, no touch":      {giants: []string{"holder"}, distance: twoSizes, wantHolder: "holder"},
		"giant receiver, in touch":    {giants: []string{"victim"}, distance: twoSizes - 1, wantHolder: "victim"},
		"giant receiver, no touch":    {giants: []string{"victim"}, distance: twoSizes, wantHolder: "holder"},
		"two giants, in touch":        {giants: []string{"holder", "victim"}, distance: twoGiants - 1, wantHolder: "victim"},
		"two giants, no touch":        {giants: []string{"holder", "victim"}, distance: twoGiants, wantHolder: "holder"},
		"nobody is a giant, no touch": {distance: 2 * normalRadius, wantHolder: "holder"},
		"the giant is another player": {giants: []string{"killer"}, distance: twoSizes - 1, wantHolder: "holder"},
		"nobody is a giant, in touch": {distance: 2*normalRadius - 1, wantHolder: "victim"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			r := newPotatoRoom(t)
			for _, id := range tt.giants {
				makeGiant(t, r.GameRoom, id)
			}
			r.at["victim"] = [2]float64{openX + tt.distance, openY}
			r.tick(t)
			r.assertHolders(t, tt.wantHolder)
		})
	}

	t.Run("the giant is the nearer one if its circle is", func(t *testing.T) {
		t.Parallel()
		r := newPotatoRoom(t)
		makeGiant(t, r.GameRoom, "victim")
		r.at["killer"] = [2]float64{openX - 35, openY}
		r.at["victim"] = [2]float64{openX + 45, openY}
		r.tick(t)
		r.assertHolders(t, "victim")
	})
}

// A giant's stomp counts before the touch, like any other, and a pass before the shake.
func TestHotPotato_Giant_StompPassAndShakeInOneTick(t *testing.T) {
	t.Parallel()
	setUp := func(t *testing.T) *potatoRoom {
		t.Helper()
		r := newPotatoRoom(t)
		makeGiant(t, r.GameRoom, "holder")
		return r
	}

	t.Run("a player that it stomps to death gets no potato", func(t *testing.T) {
		t.Parallel()
		r := setUp(t)
		startStomp(t, r.GameRoom,
			stompPlayer{id: "holder", x: openX, y: groundY - 61, dy: fastestFall},
			stompPlayer{id: "victim", x: openX, y: groundY})

		update := tickUpdate(t, r.GameRoom, r.clock)

		if deaths := deathsInUpdate(update); !maps.Equal(deaths, map[string]int{"victim": 1}) {
			t.Fatalf("deaths = %v, want the victim's", deaths)
		}
		r.assertHolders(t, "holder")
	})

	// land lets the holder come down hard on the ground, beside the victim and in touch with it
	land := func(t *testing.T, r *potatoRoom) *types.GameUpdate {
		t.Helper()
		placePlayer(r.GameRoom, roomPlayer(t, r.GameRoom, "killer"), openX-120, groundY)
		startStomp(t, r.GameRoom,
			stompPlayer{id: "victim", x: openX + 55, y: groundY},
			stompPlayer{id: "holder", x: openX, y: giantGroundY - 5, dy: fastestFall})
		return tickUpdate(t, r.GameRoom, r.clock)
	}

	t.Run("a landing in touch passes it on and throws up who gets it", func(t *testing.T) {
		t.Parallel()
		r := setUp(t)
		land(t, r)
		r.assertHolders(t, "victim")
		assertVelocity(t, r.GameRoom, "victim", 0, throwDy)
		assertVelocity(t, r.GameRoom, "killer", 0, throwDy)
	})

	t.Run("a landing as the fuse ends kills, and shakes nothing as the giant is dead", func(t *testing.T) {
		t.Parallel()
		r := setUp(t)
		r.runUntil(t, potatoFuse-testTickInterval)
		update := land(t, r)
		if deaths := deathsInUpdate(update); !maps.Equal(deaths, map[string]int{"holder": 1, "victim": 1}) {
			t.Errorf("deaths = %v, want the giant's and that of the victim, who is in reach", deaths)
		}
		assertVelocity(t, r.GameRoom, "killer", 0, 0)
		r.assertHolders(t)
	})
}

// The place of the blast is no secret, unlike that of the holder that its shield saves from it.
func TestHotPotato_CloakedHolder_BlastIsShown(t *testing.T) {
	t.Parallel()
	r := newPotatoRoom(t)
	r.givePlayerShield(t, "holder")
	r.runUntil(t, potatoFuse-200*time.Millisecond)
	takeCloak(t, r.GameRoom, r.clock, "holder")
	shimmered := storedXY(t, r.GameRoom, "holder")
	r.at["holder"] = [2]float64{openX + 100, openY}

	update := r.runUntil(t, potatoFuse)

	view := update.For("victim")
	assertExplosion(t, view, openX+100, openY)
	if pop := dataOf(view, game_objects.EventShieldPopped); pop["x"] != shimmered[0] {
		t.Errorf("the pop is at x = %v for another player, want the shimmer's, %v", pop["x"], shimmered[0])
	}
	assertHidden(t, view.ObjectStates["holder"], shimmered)
}

func TestHotPotato_Item_LeftThereByItsHolder(t *testing.T) {
	t.Parallel()
	r := newPotatoRoom(t)
	item := game_objects.NewItemGameObject("second", constants.ItemKindHotPotato, openX, openY)
	r.addObject(item)
	r.tick(t)
	if item.Taken() {
		t.Error("the holder took a second hot potato")
	}
	r.assertHolders(t, "holder")
}

func TestItemDrops_HotPotato_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindHotPotato))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	tickUpdate(t, room, clock)
	if got, want := potatoEnd(t, room, "victim"), float64(clock.Now().Add(potatoFuse).UnixMilli()); got != want {
		t.Errorf("the victim's potato explodes at %v, want %v", got, want)
	}
	assertHolds(t, room, "victim", "")
}
