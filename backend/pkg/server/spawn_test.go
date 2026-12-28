package server

import (
	"fmt"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
)

const spawnTestSeeds = 100

// placePlayer puts a player at rest at (x, y) as of the room's current sim time.
func placePlayer(room *GameRoom, player *game_objects.PlayerGameObject, x, y float64) {
	player.SetState(constants.StateX, x)
	player.SetState(constants.StateY, y)
	player.SetState(constants.StateDx, 0.0)
	player.SetState(constants.StateDy, 0.0)
	player.SetState(constants.StateLastLocUpdateTime, room.Clock().Now())
}

// playerSpawn returns where a player that has not moved yet spawned, and fails the
// test if that is not one of the map's spawn locations.
func playerSpawn(t *testing.T, room *GameRoom, id string) game_maps.Coords {
	t.Helper()
	x, y := playerXY(t, roomPlayer(t, room, id))
	if !isRespawnLocation(room, x, y) {
		t.Fatalf("player %s at (%v, %v), want a spawn location", id, x, y)
	}
	return game_maps.Coords{X: x, Y: y}
}

func TestGameRoom_TwoPlayersJoin_SpawnApart(t *testing.T) {
	t.Parallel()

	for seed := range int64(spawnTestSeeds) {
		room, _ := newManualClockRoom(t, nil, WithSeed(seed))
		if killer, victim := playerSpawn(t, room, "killer"), playerSpawn(t, room, "victim"); killer == victim {
			t.Errorf("seed %d: both players joined at %+v", seed, killer)
		}
	}
}

func TestGameRoomReset_TwoPlayers_SpawnApart(t *testing.T) {
	t.Parallel()

	room, _ := newManualClockRoom(t, nil, WithSeed(1))
	locations := len(room.currentMap().GetRespawnLocations())
	wantArrangements := locations * (locations - 1)
	resets := 50 * wantArrangements
	arrangements := make(map[[2]game_maps.Coords]int)
	for seed := range int64(resets) {
		room.reset(&seed)
		killer, victim := playerSpawn(t, room, "killer"), playerSpawn(t, room, "victim")
		if killer == victim {
			t.Errorf("seed %d: both players reset to %+v", seed, killer)
		}
		arrangements[[2]game_maps.Coords{killer, victim}]++
	}

	if len(arrangements) != wantArrangements {
		t.Errorf("resets gave %d arrangements, want %d: %v", len(arrangements), wantArrangements, arrangements)
	}
	for arrangement, count := range arrangements {
		if count < 25 {
			t.Errorf("arrangement %+v occurred %d times in %d resets, want at least 25", arrangement, count, resets)
		}
	}
}

func TestGameRoomReset_SeededSpawn_IgnoresHistory(t *testing.T) {
	t.Parallel()

	for seed := range int64(spawnTestSeeds) {
		fresh, _ := newManualClockRoom(t, nil, WithSeed(seed+1000))
		fresh.reset(&seed)

		// In the played room the victim dies and is waiting to respawn, and the
		// killer stands at one of the spawn locations.
		played, clock := newManualClockRoom(t, nil, WithSeed(seed+2000))
		killer, victim := roomPlayer(t, played, "killer"), roomPlayer(t, played, "victim")
		placeArrowOnVictim(t, played, killer, victim)
		played.Handle([]*game_objects.GameEvent{roomTick(played)})
		if !playerDead(t, victim) {
			t.Fatal("victim alive after the arrow hit")
		}
		clock.Advance(time.Second)
		locations := played.currentMap().GetRespawnLocations()
		location := locations[int(seed)%len(locations)]
		placePlayer(played, killer, location.X, location.Y)
		played.reset(&seed)

		for _, id := range []string{"killer", "victim"} {
			if got, want := playerSpawn(t, played, id), playerSpawn(t, fresh, id); got != want {
				t.Errorf("seed %d: player %s reset to %+v in the played room and %+v in the fresh one", seed, id, got, want)
			}
		}
	}
}

// respawnWithKillerAt kills the victim and brings it back while the killer stands at
// the flat test map's spawn location with index killerAt. It returns where the victim
// respawned and the killer's location.
func respawnWithKillerAt(t *testing.T, trainingOptions *TrainingOptions, seed int64, killerAt int) (got, occupied game_maps.Coords) {
	t.Helper()
	room, clock := newManualClockRoom(t, trainingOptions, WithSeed(seed))
	occupied = *room.currentMap().GetRespawnLocations()[killerAt]
	killer, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")

	placePlayer(room, killer, occupied.X, occupied.Y)
	placeArrowOnVictim(t, room, killer, victim)
	room.Handle([]*game_objects.GameEvent{roomTick(room)})
	if respawnSec := room.GetRespawnTimeSec(); respawnSec > 0 {
		if !playerDead(t, victim) {
			t.Fatal("victim alive after the arrow hit")
		}
		clock.Advance(time.Duration(respawnSec * float64(time.Second)))
		// The killer is still there when the victim comes back.
		placePlayer(room, killer, occupied.X, occupied.Y)
		room.Handle([]*game_objects.GameEvent{roomTick(room)})
	}
	if playerDead(t, victim) {
		t.Fatal("victim still dead at the respawn deadline")
	}
	return playerSpawn(t, room, "victim"), occupied
}

func TestPlayerRespawn_OccupiedLocation_UsesOther(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		trainingOptions *TrainingOptions
	}{
		{name: "respawn timer"},
		{name: "instant respawn", trainingOptions: &TrainingOptions{Enabled: true, DisableRespawnTimer: true}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			for seed := range int64(20) {
				for killerAt := range 4 {
					if got, occupied := respawnWithKillerAt(t, tt.trainingOptions, seed, killerAt); got == occupied {
						t.Errorf("seed %d, killer at location %d: victim respawned there, at %+v", seed, killerAt, got)
					}
				}
			}
		})
	}
}

func TestGameRoom_AllLocationsOccupied_StillSpawns(t *testing.T) {
	t.Parallel()

	spawns := make(map[game_maps.Coords]int)
	locations := 0
	for seed := range int64(spawnTestSeeds) {
		room, _ := newManualClockRoom(t, nil, WithSeed(seed))
		locations = len(room.currentMap().GetRespawnLocations())
		// The room has two players already. Each one takes a location of its own
		for i := 2; i < locations; i++ {
			addPlayer(t, room, fmt.Sprintf("player-%d", i))
		}
		addPlayer(t, room, "last")
		spawns[playerSpawn(t, room, "last")]++
	}
	if len(spawns) != locations {
		t.Errorf("last player spawned at %v, want a draw over all %d locations", spawns, locations)
	}
}

func TestGameRoom_DeadPlayer_DoesNotOccupyLocation(t *testing.T) {
	t.Parallel()

	for seed := range int64(spawnTestSeeds) {
		room, _ := newManualClockRoom(t, nil, WithSeed(seed))
		locations := room.currentMap().GetRespawnLocations()
		killer, victim := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")
		placePlayer(room, killer, locations[0].X, locations[0].Y)
		placePlayer(room, victim, locations[1].X, locations[1].Y)
		for i, location := range locations[2:] {
			id := fmt.Sprintf("living-%d", i)
			addPlayer(t, room, id)
			placePlayer(room, roomPlayer(t, room, id), location.X, location.Y)
		}
		killer.SetState(constants.StateDead, true)

		addPlayer(t, room, "last")
		if got := playerSpawn(t, room, "last"); got != *locations[0] {
			t.Errorf("seed %d: last player spawned at %+v, want the dead player's location %+v", seed, got, *locations[0])
		}
	}
}

func TestGameRoomSpawnLocation_OccupantDistance_DecidesFreeLocations(t *testing.T) {
	t.Parallel()

	room, err := NewGameRoom("room-id", "room", "PASSWORD", "ABCD", "testdata/flat.json", WithSeed(1))
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}
	var all []game_maps.Coords
	for _, location := range room.currentMap().GetRespawnLocations() {
		all = append(all, *location)
	}
	first, others := all[0], all[1:]

	tests := []struct {
		name      string
		occupants []game_maps.Coords
		want      []game_maps.Coords
	}{
		{name: "no occupants", want: all},
		{name: "occupant at 100 px", occupants: []game_maps.Coords{{X: first.X + 60, Y: first.Y + 80}}, want: others},
		{name: "occupant past 100 px", occupants: []game_maps.Coords{{X: first.X + 60, Y: first.Y + 81}}, want: all},
		{name: "all occupied", occupants: all, want: all},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			drawn := make(map[game_maps.Coords]bool)
			for range spawnTestSeeds {
				x, y := room.spawnLocation(tt.occupants)
				drawn[game_maps.Coords{X: x, Y: y}] = true
			}
			if len(drawn) != len(tt.want) {
				t.Errorf("drew %v, want %v", drawn, tt.want)
			}
			for _, location := range tt.want {
				if !drawn[location] {
					t.Errorf("never drew %+v", location)
				}
			}
		})
	}
}

// A respawn looks at the other players while the player is inside an event, and a state
// read waits for that event. Neither may end up waiting for the other.
func TestPlayerRespawn_ConcurrentRespawnsJoinsAndReads_DoNotDeadlock(t *testing.T) {
	t.Parallel()
	const rounds, players = 50, 4
	room, clock := newManualClockRoom(t, &TrainingOptions{Enabled: true, DisableRespawnTimer: true})
	killer := roomPlayer(t, room, "killer")
	victims := make([]*game_objects.PlayerGameObject, players)
	for i := range victims {
		id := fmt.Sprintf("victim-%d", i)
		addPlayer(t, room, id)
		victims[i] = roomPlayer(t, room, id)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for round := range rounds {
			for _, victim := range victims {
				placeArrowOnVictim(t, room, killer, victim)
			}
			clock.Advance(time.Millisecond)
			objects := room.ObjectManager.GetAllObjects()
			runConcurrently(3*players, func(i int) {
				switch i % 3 {
				case 0: // the tick that kills and respawns one victim
					victims[i/3].Handle(roomTick(room), objects)
				case 1:
					room.GetAllGameObjectStates()
				case 2:
					id := fmt.Sprintf("joined-%d-%d", round, i)
					addPlayer(t, room, id)
					room.RemovePlayer(id)
				}
			})
			for i, victim := range victims {
				if x, y := playerXY(t, victim); !isRespawnLocation(room, x, y) {
					t.Errorf("round %d: victim %d at (%v, %v), want it respawned", round, i, x, y)
				}
			}
			room.reset(nil)
		}
	}()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		t.Fatal("deadlock: the rounds have not finished after 30 s")
	}
}
