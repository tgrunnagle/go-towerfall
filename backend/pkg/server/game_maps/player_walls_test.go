package game_maps

import (
	"math"
	"math/rand"
	"slices"
	"sync"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// wallDepth returns how far a player of a radius centered at (x, y) reaches into the deepest
// solid object among objects; zero or less means it overlaps none. Jump pads and spikes are not
// solid, and a player may be in them.
func wallDepth(x, y, radius float64, objects []game_objects.GameObject) float64 {
	deepest := math.Inf(-1)
	for _, block := range objects {
		if solid, exists := block.GetProperty(game_objects.GameObjectPropertyIsSolid); !exists || !solid.(bool) {
			continue
		}
		corners := block.GetBoundingShape().(*geo.Polygon).Points
		offX := math.Max(corners[0].X-x, x-corners[2].X)
		offY := math.Max(corners[0].Y-y, y-corners[2].Y)
		dist := math.Hypot(math.Max(offX, 0), math.Max(offY, 0))
		if offX < 0 && offY < 0 {
			dist = math.Max(offX, offY)
		}
		deepest = math.Max(deepest, radius-dist)
	}
	return deepest
}

// Random play on every map, with keys landing between ticks, never puts a player
// inside a block.
func TestPlayer_RandomPlayOnEveryMap_NeverEntersWalls(t *testing.T) {
	t.Parallel()

	mapTypes, err := GetValidMapTypes()
	if err != nil {
		t.Fatal(err)
	}
	for _, tick := range []time.Duration{20 * time.Millisecond, 100 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			// Wall jumps by a committed player are counted over all maps: on a map with a
			// shaft out of the room a falling player's commitment ends at the wrap, so it
			// makes few of them there.
			var mu sync.Mutex
			kicks := 0
			t.Run("maps", func(t *testing.T) {
				for _, mapType := range mapTypes {
					t.Run(mapType, func(t *testing.T) {
						t.Parallel()
						gameMap, err := CreateMap(MapType("meta/" + mapType + ".json"))
						if err != nil {
							t.Fatal(err)
						}
						dashes, mapKicks := 0, 0
						for seed := range int64(20) {
							seedDashes, seedKicks, _ := playRandomly(t, gameMap, seed, tick, false)
							dashes += seedDashes
							mapKicks += seedKicks
						}
						if dashes < 100 {
							t.Errorf("dashing after %d keys, want at least 100 for the play to cover dashes", dashes)
						}
						mu.Lock()
						kicks += mapKicks
						mu.Unlock()
					})
				}
			})
			if want := 10 * len(mapTypes); kicks < want {
				t.Errorf("%d wall jumps by a committed player, want at least %d for the play to cover them", kicks, want)
			}
		})
	}
}

// The same for a player that grows to a giant and shrinks again, wherever that happens.
func TestGiant_RandomPlayOnEveryMap_NeverEntersWalls(t *testing.T) {
	t.Parallel()

	mapTypes, err := GetValidMapTypes()
	if err != nil {
		t.Fatal(err)
	}
	for _, tick := range []time.Duration{20 * time.Millisecond, 100 * time.Millisecond} {
		for _, mapType := range mapTypes {
			t.Run(tick.String()+" "+mapType, func(t *testing.T) {
				t.Parallel()
				gameMap, err := CreateMap(MapType("meta/" + mapType + ".json"))
				if err != nil {
					t.Fatal(err)
				}
				giantTicks := 0
				for seed := range int64(20) {
					_, _, seedTicks := playRandomly(t, gameMap, seed, tick, true)
					giantTicks += seedTicks
				}
				if giantTicks == 0 {
					t.Error("the player was never a giant")
				}
			})
		}
	}
}

// endsCommitmentAtWall reports whether a player that had made jumpsBefore air moves has
// just been kicked off a wall, as far as its state shows: committed before, with one air
// move left now, and moving away from a block within 4 px of its side.
func endsCommitmentAtWall(player *game_objects.PlayerGameObject, jumpsBefore interface{}, blocks []game_objects.GameObject) bool {
	jumps, _ := player.GetStateValue(constants.StateJumpCount)
	if jumpsBefore != constants.PlayerMaxJumps || jumps != constants.PlayerMaxJumps-1 {
		return false
	}
	x, _ := player.GetStateValue(constants.StateX)
	y, _ := player.GetStateValue(constants.StateY)
	dx, _ := player.GetStateValue(constants.StateDx)
	towardsWall := math.Copysign(constants.PlayerWallJumpReachPx, -dx.(float64))
	return wallDepth(x.(float64)+towardsWall, y.(float64), constants.PlayerRadius, blocks) > 0.01
}

// playRandomly returns the number of keys after which the player was dashing, and of
// those that kicked a committed player off a wall. With giant the player takes the giant item
// every 10 s, and giantTicks counts the ticks after which it was a giant.
func playRandomly(t *testing.T, gameMap *BaseMap, seed int64, tick time.Duration, giant bool) (dashes, kicks, giantTicks int) {
	t.Helper()
	const ticks = 3000
	rng := rand.New(rand.NewSource(seed)) //nolint:gosec // G404: seeded test input, not security-sensitive
	clock := simclock.NewManualClock()
	spawns := gameMap.GetRespawnLocations()
	spawn := spawns[int(seed)%len(spawns)]
	player := game_objects.NewPlayerGameObject("p", "p", "t",
		func() (float64, float64) { return spawn.X, spawn.Y }, gameMap.WrapPosition, clock)
	blocks := gameMap.GetOrderedObjects()
	objects := append(append([]game_objects.GameObject{}, blocks...), player)

	check := func(step int, after string) {
		t.Helper()
		x, _ := player.GetStateValue(constants.StateX)
		y, _ := player.GetStateValue(constants.StateY)
		radius, _ := player.GetStateValue(constants.StateRadius)
		if depth := wallDepth(x.(float64), y.(float64), radius.(float64), blocks); depth > 0.01 {
			t.Fatalf("seed %d, step %d: after %s the player at (%.2f, %.2f) is %.2f px inside a block",
				seed, step, after, x, y, depth)
		}
	}
	for step := range ticks {
		keyAt := time.Duration(rng.Int63n(int64(tick)))
		clock.Advance(keyAt)
		if rng.Float64() < 0.02 {
			player.Handle(game_objects.NewGameEvent("r", game_objects.EventPlayerDirection, map[string]interface{}{
				"playerId":  "p",
				"direction": rng.Float64() * 2 * math.Pi,
			}, 1, nil), objects)
		}
		if rng.Float64() < 0.1 {
			jumpsBefore, _ := player.GetStateValue(constants.StateJumpCount)
			player.Handle(game_objects.NewGameEvent("r", game_objects.EventPlayerKeyInput, map[string]interface{}{
				"playerId": "p",
				"key":      []string{"W", "W", "A", "D", "S", "SPACE", "SPACE"}[rng.Intn(7)],
				"isDown":   rng.Float64() < 0.8,
			}, 1, nil), objects)
			check(step, "a key")
			if player.GetState()[constants.StateDashing].(bool) {
				dashes++
			}
			if endsCommitmentAtWall(player, jumpsBefore, blocks) {
				kicks++
			}
		}
		clock.Advance(tick - keyAt)
		tickObjects := objects
		if giant && step%int(10*time.Second/tick) == 0 {
			x, y, _ := player.Location()
			tickObjects = append(slices.Clone(objects), game_objects.NewItemGameObject("i", constants.ItemKindGiant, x, y))
		}
		player.Handle(game_objects.NewGameEvent("r", game_objects.EventGameTick, nil, 1, nil), tickObjects)
		check(step, "a tick")
		if radius, _ := player.GetStateValue(constants.StateRadius); radius == constants.GiantRadiusPx {
			giantTicks++
		}
	}
	return dashes, kicks, giantTicks
}

// A key pressed while the player is past the wrap line above a roof, where a floor
// in the wrap area blocks the wrap, must not leave the player hovering there.
func TestPlayer_KeyPastBlockedWrapLine_LandsBackOnRoof(t *testing.T) {
	t.Parallel()
	// The test map's view is 200 px high, so a wrap up lands at y=240, inside the
	// floor at y=220 to 260.
	rows := []string{"BBBBBBBBBB"}
	for range 10 {
		rows = append(rows, "..........")
	}
	rows = append(rows, "BBBBBBBBBB", "BBBBBBBBBB")
	gameMap := loadMap(t, writeMap(t, layout(rows...)))
	const roofY = -constants.PlayerRadius // the roof's top is y=0
	const tick = 20 * time.Millisecond
	clock := simclock.NewManualClock()
	player := game_objects.NewPlayerGameObject("p", "p", "t",
		func() (float64, float64) { return 100, roofY }, gameMap.WrapPosition, clock)
	objects := append(append([]game_objects.GameObject{}, gameMap.GetOrderedObjects()...), player)
	handle := func(eventType game_objects.EventType, data map[string]interface{}) {
		player.Handle(game_objects.NewGameEvent("r", eventType, data, 1, nil), objects)
	}
	jump := map[string]interface{}{"playerId": "p", "key": "W", "isDown": true}

	handle(game_objects.EventPlayerKeyInput, jump)
	clock.Advance(tick)
	handle(game_objects.EventGameTick, nil)
	// The second tick would cross the wrap line at y=-40 and be stopped there, so the
	// key has to come within it, once the player is past the line.
	const keyAfter = 19 * time.Millisecond
	clock.Advance(keyAfter)
	if y := player.GetState()[constants.StateY].(float64); y >= -constants.RoomWrapDistancePx {
		t.Fatalf("y = %v when the key arrives, want past the wrap line", y)
	}
	handle(game_objects.EventPlayerKeyInput, jump)
	if y, _ := player.GetStateValue(constants.StateY); y.(float64) < -constants.RoomWrapDistancePx {
		t.Errorf("y = %v after the key, want no further up than the wrap line", y)
	}
	clock.Advance(tick - keyAfter)
	for range 100 {
		handle(game_objects.EventGameTick, nil)
		clock.Advance(tick)
	}
	if y, _ := player.GetStateValue(constants.StateY); math.Abs(y.(float64)-roofY) > 1e-3 {
		t.Errorf("y = %v after 2 s, want %v (back on the roof)", y, roofY)
	}
}
