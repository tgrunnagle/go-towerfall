package server

import (
	"math"
	"reflect"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// tileSize is the size of a jump pad or spikes, a cell of a map.
const tileSize = constants.BlockSizeUnitPixels

// padThrowDy is the velocity of a player that a jump pad has thrown up, in px/s.
const padThrowDy = -constants.JumpPadSpeedMetersPerSec * constants.PxPerMeter

// addPad puts a jump pad in the cell whose top left corner is at (x, y).
func addPad(room *GameRoom, id string, x, y float64) {
	room.addObject(game_objects.NewJumpPadGameObject(id, x, y, tileSize, tileSize))
}

// addSpikes puts spikes in the cell whose top left corner is at (x, y).
func addSpikes(room *GameRoom, id string, x, y float64) {
	room.addObject(game_objects.NewSpikesGameObject(id, x, y, tileSize, tileSize))
}

// tileRoom returns a room on the flat test map whose two first players are dead for good, with a
// player "player" at rest at (x, y).
func tileRoom(t *testing.T, x, y float64, opts ...RoomOption) (*GameRoom, *simclock.ManualClock, *game_objects.PlayerGameObject) {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, opts...)
	sideline(t, room)
	return room, clock, joinAt(t, room, "player", x, y)
}

// stateNumber returns a number in a player's stored state.
func stateNumber(t *testing.T, player *game_objects.PlayerGameObject, key string) float64 {
	t.Helper()
	value, _ := player.GetStateValue(key)
	switch v := value.(type) {
	case float64:
		return v
	case int:
		return float64(v)
	}
	t.Fatalf("the player has %s = %v", key, value)
	return 0
}

// eventsOf returns the data of an update's events of a type.
func eventsOf(update *types.GameUpdate, eventType game_objects.EventType) []map[string]interface{} {
	var events []map[string]interface{}
	for _, event := range update.Events {
		if event.Type == eventType {
			events = append(events, event.Data)
		}
	}
	return events
}

func TestJumpPad_ThrowsUp(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name string
		// setUp puts the player in place for the ticks
		setUp func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject)
		padX  float64
		padY  float64
	}{
		{
			name: "walks onto it", padX: 340, padY: groundY,
			setUp: func(t *testing.T, room *GameRoom, _ *game_objects.PlayerGameObject) {
				t.Helper()
				pressKey(room, "player", "D")
			},
		},
		{
			name: "dashes onto it", padX: 340, padY: groundY,
			setUp: func(t *testing.T, room *GameRoom, _ *game_objects.PlayerGameObject) {
				t.Helper()
				pressKey(room, "player", "D")
				pressKey(room, "player", "SPACE")
				if !roomPlayer(t, room, "player").GetState()[constants.StateDashing].(bool) {
					t.Fatal("the player does not dash")
				}
			},
		},
		{
			name: "falls onto it with no air moves left", padX: 290, padY: groundY,
			setUp: func(t *testing.T, room *GameRoom, player *game_objects.PlayerGameObject) {
				t.Helper()
				placePlayer(room, player, 300, 480)
				player.SetState(constants.StateJumpCount, constants.PlayerMaxJumps)
				player.SetState(constants.StateDy, 300.0)
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock, player := tileRoom(t, 300, groundY)
			addPad(room, "pad", tt.padX, tt.padY)
			tt.setUp(t, room, player)

			var throws []map[string]interface{}
			for range 20 {
				throws = append(throws, eventsOf(tickUpdate(t, room, clock), game_objects.EventJumpPadUsed)...)
				if len(throws) > 0 {
					break
				}
			}
			if len(throws) != 1 {
				t.Fatalf("%d throws in 0.4 s, want 1", len(throws))
			}
			want := map[string]interface{}{"objectID": "player", "x": tt.padX, "y": tt.padY}
			if !reflect.DeepEqual(throws[0], want) {
				t.Errorf("the event has %v, want %v", throws[0], want)
			}
			if dy := stateNumber(t, player, constants.StateDy); dy != padThrowDy {
				t.Errorf("dy = %v after the throw, want %v", dy, padThrowDy)
			}
			if jumps := stateNumber(t, player, constants.StateJumpCount); jumps != 0 {
				t.Errorf("%v air moves used after the throw, want 0: it is a landing", jumps)
			}
			if player.GetState()[constants.StateDashing].(bool) {
				t.Error("the player still dashes after the throw")
			}

			// It rises about 257 px, against 200 px for a jump, and is thrown once on the way
			startY := stateNumber(t, player, constants.StateY)
			topY := startY
			for range 40 {
				update := tickUpdate(t, room, clock)
				if more := eventsOf(update, game_objects.EventJumpPadUsed); len(more) != 0 {
					t.Fatalf("thrown again on the way up: %v", more)
				}
				topY = math.Min(topY, stateNumber(t, player, constants.StateY))
			}
			if rise := startY - topY; math.Abs(rise-257) > 8 {
				t.Errorf("the player rose %v px, want about 257", rise)
			}
		})
	}
}

func TestJumpPad_FromBelow_Unchanged(t *testing.T) {
	t.Parallel()
	room, clock, player := tileRoom(t, 400, 360)
	// A pad in the air, which the player jumps through from below
	addPad(room, "pad", 390, 300)
	player.SetState(constants.StateDy, -500.0)
	wantDy := -500.0
	for range 10 {
		update := tickUpdate(t, room, clock)
		wantDy += constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter * testTickInterval.Seconds()
		if throws := eventsOf(update, game_objects.EventJumpPadUsed); len(throws) != 0 {
			t.Fatalf("thrown on the way up: %v", throws)
		}
		if dy := stateNumber(t, player, constants.StateDy); math.Abs(dy-wantDy) > 1e-6 {
			t.Fatalf("dy = %v, want %v, as without a pad", dy, wantDy)
		}
	}
	if y := stateNumber(t, player, constants.StateY); y > 300 {
		t.Fatalf("the player is at y=%v, want past the pad, which ends at 300", y)
	}
}

// assertSpikesDeath checks that an update has a death of the player in spikes, which gives nobody a
// kill, and that the player is dead.
func assertSpikesDeath(t *testing.T, update *types.GameUpdate, player *game_objects.PlayerGameObject) {
	t.Helper()
	death := deathEventsOf(update)["player"]
	if death == nil {
		t.Fatal("no death of the player")
	}
	if death["killerID"] != "" || death["cause"] != "spikes" {
		t.Errorf("the death has killer %q and cause %v, want nobody and spikes", death["killerID"], death["cause"])
	}
	if !playerDead(t, player) {
		t.Error("the player is not dead")
	}
}

func TestSpikes_Kill(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name  string
		x, y  float64
		setUp func(t *testing.T, room *GameRoom, clock *simclock.ManualClock, player *game_objects.PlayerGameObject)
	}{
		{
			name: "walking", x: 300, y: groundY,
			setUp: func(t *testing.T, room *GameRoom, _ *simclock.ManualClock, _ *game_objects.PlayerGameObject) {
				t.Helper()
				pressKey(room, "player", "D")
			},
		},
		{
			name: "falling", x: 350, y: 300,
			setUp: func(*testing.T, *GameRoom, *simclock.ManualClock, *game_objects.PlayerGameObject) {},
		},
		{
			name: "dashing", x: 300, y: groundY,
			setUp: func(t *testing.T, room *GameRoom, _ *simclock.ManualClock, _ *game_objects.PlayerGameObject) {
				t.Helper()
				pressKey(room, "player", "D")
				pressKey(room, "player", "SPACE")
			},
		},
		{
			// The hole lies at (openX, bombLandY), and the spikes between it and the player
			name: "pulled by a black hole", x: besideHole(-150), y: groundY,
			setUp: func(t *testing.T, room *GameRoom, clock *simclock.ManualClock, _ *game_objects.PlayerGameObject) {
				t.Helper()
				landHole(t, room, clock)
			},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			recorder := &siemRecorder{}
			room, clock, player := tileRoom(t, tt.x, tt.y, withSIEMEvents(newSIEMEvents(recorder.provider())))
			addSpikes(room, "spikes", 340, groundY)
			tt.setUp(t, room, clock, player)
			recorder.take()
			flyingBefore, landedBefore := usableArrows(room)

			var update *types.GameUpdate
			for range 100 {
				if update = tickUpdate(t, room, clock); len(deathEventsOf(update)) > 0 {
					break
				}
			}
			assertSpikesDeath(t, update, player)
			if stats, _ := room.GetPlayerStats("player"); stats.Deaths != 1 || stats.Kills != 0 {
				t.Errorf("the player has %d deaths and %d kills, want 1 and 0", stats.Deaths, stats.Kills)
			}
			recorder.assertEvents(t, siemEvent{"towerfall.player.died", map[string]any{
				"room.id": "room-id", "room.mode": "free_play", "player.id": "player", "cause": "other",
			}})
			// As any death does, it leaves an arrow
			if flying, landed := usableArrows(room); flying+landed != flyingBefore+landedBefore+1 {
				t.Errorf("%d arrows, want the one the player dropped", flying+landed)
			}
		})
	}
}

func TestSpikes_EdgeAndShield(t *testing.T) {
	t.Parallel()
	// The spikes' cell is from x=340 to 360 on the ground, and kills without 4 px on each side
	for _, tt := range []struct {
		name  string
		x     float64
		lives bool
	}{
		{name: "the circle ends where the cell begins", x: 320, lives: true},
		{name: "the circle ends 4 px into the cell", x: 324, lives: true},
		{name: "the circle ends 6 px into the cell", x: 326, lives: false},
		{name: "the circle begins where the cell ends", x: 380, lives: true},
		{name: "the circle begins 4 px into the cell from its right", x: 376, lives: true},
		{name: "the circle begins 6 px into the cell from its right", x: 374, lives: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock, player := tileRoom(t, tt.x, groundY)
			addSpikes(room, "spikes", 340, groundY)
			runTicks(room, clock, 500*time.Millisecond)
			if x := stateNumber(t, player, constants.StateX); x != tt.x {
				t.Fatalf("the player moved to x=%v", x)
			}
			if dead := playerDead(t, player); dead == tt.lives {
				t.Errorf("dead = %v after 0.5 s, want %v", dead, !tt.lives)
			}
		})
	}

	t.Run("a shield saves once", func(t *testing.T) {
		t.Parallel()
		room, clock, player := tileRoom(t, 200, groundY)
		room.addObject(game_objects.NewItemGameObject("shield", constants.ItemKindShield, 200, groundY))
		tickUpdate(t, room, clock)
		assertShield(t, room, "player", true)
		addSpikes(room, "spikes", 340, groundY)
		placePlayer(room, player, 350, groundY)

		update := tickUpdate(t, room, clock)
		if len(popsIn(update)) != 1 || len(deathEventsOf(update)) != 0 {
			t.Fatalf("pops %v and deaths %v, want the shield to pop and no death", popsIn(update), deathEventsOf(update))
		}
		poppedAt := clock.Now()
		for {
			update = tickUpdate(t, room, clock)
			if len(popsIn(update)) != 0 {
				t.Fatal("the shield popped again")
			}
			if len(deathEventsOf(update)) > 0 {
				break
			}
			if clock.Now().Sub(poppedAt) > time.Second {
				t.Fatal("the player stays in the spikes 1 s after its shield popped, and lives")
			}
		}
		assertSpikesDeath(t, update, player)
		if after := clock.Now().Sub(poppedAt); after <= time.Duration(constants.PlayerShieldGraceSec*float64(time.Second)) {
			t.Errorf("the player died %v after its shield popped, within the grace", after)
		}
	})
}

// arrowFlight returns where an arrow comes to rest that starts at (x, y) with the velocity
// (dx, dy), in a room with a post at x=600 and, if tiles, a pad and spikes in its way.
func arrowFlight(t *testing.T, tiles bool, x, y, dx, dy float64) [2]float64 {
	t.Helper()
	room, clock, _ := tileRoom(t, 100, groundY)
	addPost(room, "post", 600, 400)
	if tiles {
		for i, cell := range [][2]float64{{390, 480}, {390, 520}, {540, 420}, {560, 420}} {
			if i%2 == 0 {
				addPad(room, "pad"+string(rune('0'+i)), cell[0], cell[1])
			} else {
				addSpikes(room, "spikes"+string(rune('0'+i)), cell[0], cell[1])
			}
		}
	}
	placeArrow(room, "arrow", roomPlayer(t, room, "player"), x, y, false)
	arrow := storedArrow(t, room, "arrow")
	arrow.SetState(constants.StateDx, dx)
	arrow.SetState(constants.StateDy, dy)
	for range 50 {
		tickUpdate(t, room, clock)
	}
	if grounded, _ := arrow.GetStateValue(constants.StateArrowGrounded); grounded != true {
		t.Fatal("the arrow has not landed")
	}
	return arrowXY(arrow)
}

func TestTiles_ArrowsPass(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name         string
		x, y, dx, dy float64
	}{
		// Down through a pad and spikes on the ground
		{name: "falling onto the ground", x: 400, y: 440, dx: 0, dy: 500},
		// Right through a pad and spikes in front of the post
		{name: "flying into a post", x: 450, y: 430, dx: 800, dy: 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			want := arrowFlight(t, false, tt.x, tt.y, tt.dx, tt.dy)
			if got := arrowFlight(t, true, tt.x, tt.y, tt.dx, tt.dy); got != want {
				t.Errorf("the arrow lands at %v through a pad and spikes, want %v, as without them", got, want)
			}
		})
	}
}

func TestJumpPad_Event_HiddenWithCloak(t *testing.T) {
	t.Parallel()
	// The victim has a cloak, and the killer none
	for _, thrown := range []string{"victim", "killer"} {
		t.Run(thrown+" thrown", func(t *testing.T) {
			t.Parallel()
			room, clock, _ := newCloakRoom(t)
			// The victim falls
			runTicks(room, clock, 100*time.Millisecond)
			if thrown == "killer" {
				// Falling in the air, as the victim is
				killer := roomPlayer(t, room, "killer")
				placePlayer(room, killer, openX+200, openY)
				killer.SetState(constants.StateDy, 100.0)
			}
			at := storedXY(t, room, thrown)
			// The pad's cell is under the player's centre, which falls
			padX, padY := math.Floor(at[0]/tileSize)*tileSize, math.Floor(at[1]/tileSize)*tileSize
			addPad(room, "pad", padX, padY)

			update := tickUpdate(t, room, clock)
			want := []map[string]interface{}{{"objectID": thrown, "x": padX, "y": padY}}
			if got := eventsOf(update, game_objects.EventJumpPadUsed); !reflect.DeepEqual(got, want) {
				t.Fatalf("spectators get %v, want %v", got, want)
			}
			if got := eventsOf(update.For(thrown), game_objects.EventJumpPadUsed); !reflect.DeepEqual(got, want) {
				t.Errorf("the thrown player gets %v, want %v", got, want)
			}
			other := map[string]string{"victim": "killer", "killer": "victim"}[thrown]
			got := eventsOf(update.For(other), game_objects.EventJumpPadUsed)
			if thrown == "victim" && len(got) != 0 {
				t.Errorf("the killer gets the throw of the cloaked victim: %v", got)
			}
			if thrown == "killer" && !reflect.DeepEqual(got, want) {
				t.Errorf("the cloaked victim gets %v of the killer, who has no cloak, want %v", got, want)
			}
			if got := eventsOf(update.For("somebody else"), game_objects.EventJumpPadUsed); (thrown == "victim") != (len(got) == 0) {
				t.Errorf("another player gets %v of the %s", got, thrown)
			}
		})
	}
}

// The spikes' cell from above: one that ends 4 px into the cell from its top lives, one 6 px in dies.
// The player rests on a post, which holds it at that height
func TestSpikes_TopInset(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name   string
		inCell float64
		lives  bool
	}{
		{name: "the circle ends where the cell begins", inCell: 0, lives: true},
		{name: "the circle ends 4 px into the cell", inCell: 4, lives: true},
		{name: "the circle ends 6 px into the cell", inCell: 6, lives: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			// The spikes hang in the air from y=400; the post's top holds the player's circle there
			const spikesTop = 400.0
			top := spikesTop + tt.inCell
			room, clock, player := tileRoom(t, 350, top-constants.PlayerRadius)
			addPost(room, "post", 340, top)
			addSpikes(room, "spikes", 340, spikesTop)
			runTicks(room, clock, 500*time.Millisecond)
			if y := stateNumber(t, player, constants.StateY); !playerDead(t, player) && y != top-constants.PlayerRadius {
				t.Fatalf("the player moved to y=%v", y)
			}
			if dead := playerDead(t, player); dead == tt.lives {
				t.Errorf("dead = %v after 0.5 s, want %v", dead, !tt.lives)
			}
		})
	}
}

// A dead player on a pad or in spikes is neither thrown nor killed again
func TestTiles_DeadPlayer_Unchanged(t *testing.T) {
	t.Parallel()
	for _, objectType := range []string{constants.ObjectTypeJumpPad, constants.ObjectTypeSpikes} {
		t.Run(objectType, func(t *testing.T) {
			t.Parallel()
			room, clock, player := tileRoom(t, 350, groundY)
			player.StartDead()
			if objectType == constants.ObjectTypeJumpPad {
				addPad(room, "tile", 340, groundY)
			} else {
				addSpikes(room, "tile", 340, groundY)
			}
			for range 10 {
				clock.Advance(testTickInterval)
				result := applyEvent(room, roomTick(room))
				for _, event := range result.Events {
					if event.EventType == game_objects.EventJumpPadUsed || event.EventType == game_objects.EventPlayerDied {
						t.Fatalf("a %s event for a dead player: %v", event.EventType, event.Data)
					}
				}
			}
			if dy := stateNumber(t, player, constants.StateDy); dy != 0 {
				t.Errorf("dy = %v, want 0", dy)
			}
			if stats, _ := room.GetPlayerStats("player"); stats.Deaths != 0 {
				t.Errorf("%d deaths, want none", stats.Deaths)
			}
		})
	}
}

// A player whom a stomp or a blast kills in the tick it enters spikes gives its killer the kill,
// and dies once
func TestSpikes_KillInTheSameTick_Counts(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name string
		// setUp sets up the kill for the next tick, and returns the victim's spikes cell
		setUp func(t *testing.T, room *GameRoom) (x, y float64)
	}{
		{name: "stomp", setUp: func(t *testing.T, room *GameRoom) (float64, float64) {
			t.Helper()
			startStomp(t, room,
				stompPlayer{id: "killer", x: openX, y: groundY - 41, dy: fastestFall},
				stompPlayer{id: "victim", x: openX, y: groundY})
			return openX - tileSize/2, groundY
		}},
		{name: "blast", setUp: func(t *testing.T, room *GameRoom) (float64, float64) {
			t.Helper()
			placePlayer(room, roomPlayer(t, room, "killer"), 600, 100)
			placePlayer(room, roomPlayer(t, room, "victim"), openX+50, groundY)
			dropBombArrow(t, room)
			return openX + 50 - tileSize/2, groundY
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			x, y := tt.setUp(t, room)
			// The spikes come under the victim now, so the tick of the kill is the first they can kill in
			addSpikes(room, "spikes", x, y)

			update := tickUpdate(t, room, clock)
			deaths := deathEventsOf(update)
			if len(deaths) != 1 || deaths["victim"]["killerID"] != "killer" {
				t.Fatalf("deaths %v, want the killer to kill the victim", deaths)
			}
			if cause, exists := deaths["victim"]["cause"]; exists {
				t.Errorf("the cause is %v, want none", cause)
			}
			if stats, _ := room.GetPlayerStats("victim"); stats.Deaths != 1 {
				t.Errorf("the victim has %d deaths, want 1", stats.Deaths)
			}
			if stats, _ := room.GetPlayerStats("killer"); stats.Kills != 1 {
				t.Errorf("the killer has %d kills, want 1", stats.Kills)
			}
		})
	}
}
