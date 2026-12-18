package server

import (
	"fmt"
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
)

const (
	landedLifetime     = 15 * time.Second
	splitExtraLifetime = 10 * time.Second
)

// roomArrows returns the room's arrows in the order they entered it.
func roomArrows(room *GameRoom) []*game_objects.ArrowGameObject {
	var arrows []*game_objects.ArrowGameObject
	for _, obj := range room.ObjectManager.GetAllObjects() {
		if arrow, ok := obj.(*game_objects.ArrowGameObject); ok {
			arrows = append(arrows, arrow)
		}
	}
	return arrows
}

// shootSplit makes a player at (openX, openY) that holds a split arrow shoot at (x, y), and
// returns the arrows of the shot: the middle one first.
func shootSplit(t *testing.T, room *GameRoom, id string, x, y float64) []*game_objects.ArrowGameObject {
	t.Helper()
	shooter := roomPlayer(t, room, id)
	placePlayer(room, shooter, openX, openY)
	shooter.SetState(constants.StateItem, constants.ItemKindSplit)
	before := len(roomArrows(room))
	click(room, id, 0, true, x, y)
	click(room, id, 0, false, x, y)
	arrows := roomArrows(room)[before:]
	if len(arrows) != 3 {
		t.Fatalf("the shot made %d arrows, want 3", len(arrows))
	}
	return arrows
}

// sendFlying makes arrow fly to the right, into a player at (openX, openY).
func sendFlying(room *GameRoom, arrow *game_objects.ArrowGameObject) {
	arrow.SetState(constants.StateX, openX-35)
	arrow.SetState(constants.StateY, openY)
	arrow.SetState(constants.StateDx, 500.0)
	arrow.SetState(constants.StateDy, 0.0)
	arrow.SetState(constants.StateLastLocUpdateTime, room.Clock().Now())
}

func velocity(arrow *game_objects.ArrowGameObject) (float64, float64) {
	dx, _ := arrow.GetStateValue(constants.StateDx)
	dy, _ := arrow.GetStateValue(constants.StateDy)
	return dx.(float64), dy.(float64)
}

func inRoom(room *GameRoom, arrow *game_objects.ArrowGameObject) bool {
	obj, exists := room.ObjectManager.GetObject(arrow.GetID())
	return exists && obj != nil
}

func TestSplitArrow_ThreeForOne(t *testing.T) {
	t.Parallel()
	for name, aim := range map[string]struct{ x, y float64 }{
		"right": {openX + 100, openY},
		"up":    {openX, openY - 100},
		"left":  {openX - 100, openY + 50},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			clock.Advance(testTickInterval)
			arrows := shootSplit(t, room, "killer", aim.x, aim.y)
			shooter := roomPlayer(t, room, "killer")

			if got := storedArrowCount(t, shooter); got != constants.PlayerStartingArrows-1 {
				t.Errorf("the shooter has %d arrows, want %d", got, constants.PlayerStartingArrows-1)
			}
			assertHolds(t, room, "killer", "")
			assertStats(t, room, "killer", PlayerStats{ActionCounts: game_objects.ActionCounts{ArrowsShot: 1}})

			middleDx, middleDy := velocity(arrows[0])
			if got, want := math.Atan2(middleDy, middleDx), math.Atan2(aim.y-openY, aim.x-openX); math.Abs(got-want) > 1e-9 {
				t.Errorf("the middle arrow flies at %v rad, want %v", got, want)
			}
			for i, wantTurn := range []float64{0, -12, 12} {
				dx, dy := velocity(arrows[i])
				turn := math.Atan2(middleDx*dy-middleDy*dx, middleDx*dx+middleDy*dy) * 180 / math.Pi
				if math.Abs(turn-wantTurn) > 1e-9 {
					t.Errorf("arrow %d is turned %v degrees, want %v", i, turn, wantTurn)
				}
				if got, want := math.Hypot(dx, dy), math.Hypot(middleDx, middleDy); math.Abs(got-want) > 1e-9 {
					t.Errorf("arrow %d has speed %v, want %v", i, got, want)
				}
				wantKind := ""
				if i == 0 {
					wantKind = constants.ItemKindSplit
				}
				if got := arrowKind(arrows[i]); got != wantKind {
					t.Errorf("arrow %d has kind %q, want %q", i, got, wantKind)
				}
			}

			// The next shot is an ordinary one
			clock.Advance(shotCooldown)
			click(room, "killer", 0, true, aim.x, aim.y)
			click(room, "killer", 0, false, aim.x, aim.y)
			if got := len(roomArrows(room)); got != 4 {
				t.Errorf("the room has %d arrows after a second shot, want 4", got)
			}
		})
	}
}

// Every arrow of the shot reaches the clients as an object of its own.
func TestSplitArrow_SendsThreeArrows(t *testing.T) {
	t.Parallel()
	room, _ := newManualClockRoom(t, nil)
	shooter := roomPlayer(t, room, "killer")
	placePlayer(room, shooter, openX, openY)
	shooter.SetState(constants.StateItem, constants.ItemKindSplit)
	click(room, "killer", 0, true, openX+100, openY)
	update := eventUpdate(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
		"playerId": "killer", "button": 0, "isDown": false, "x": openX + 100.0, "y": openY,
	}, 1, nil))

	states := 0
	for _, state := range update.ObjectStates {
		if state["objectType"] == constants.ObjectTypeArrow {
			states++
		}
	}
	if states != 3 {
		t.Errorf("the update has %d arrows, want 3", states)
	}
}

// The extra arrows vanish sooner than the middle one, which is like any other.
func TestSplitArrow_ArrowsVanish(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	clock.Advance(testTickInterval)
	arrows := shootSplit(t, room, "killer", openX, openY+100)
	// Out of the arrows' way
	placePlayer(room, roomPlayer(t, room, "killer"), 100, groundY)
	placePlayer(room, roomPlayer(t, room, "victim"), 700, groundY)

	landedAt := make(map[int]time.Duration)
	goneAt := make(map[int]time.Duration)
	destroyed := make(map[string]bool)
	for elapsed := testTickInterval; elapsed <= 3*splitExtraLifetime; elapsed += testTickInterval {
		clock.Advance(testTickInterval)
		for _, event := range eventUpdate(room, roomTick(room)).Events {
			if event.Type == game_objects.EventObjectDestroyed {
				destroyed[event.Data["objectID"].(string)] = true
			}
		}
		for i, arrow := range arrows {
			if _, gone := goneAt[i]; !gone && !inRoom(room, arrow) {
				goneAt[i] = elapsed
			}
			if _, landed := landedAt[i]; !landed && arrow.GetState()[constants.StateArrowGrounded].(bool) {
				landedAt[i] = elapsed
			}
		}
	}

	if len(landedAt) != 3 {
		t.Fatalf("%d arrows landed, want 3", len(landedAt))
	}
	if got := arrowKind(arrows[0]); got != "" {
		t.Errorf("the landed middle arrow has kind %q, want none", got)
	}
	for i, lifetime := range []time.Duration{landedLifetime, splitExtraLifetime, splitExtraLifetime} {
		if got, want := goneAt[i], landedAt[i]+lifetime; got != want {
			t.Errorf("arrow %d landed at %v and was gone at %v, want %v", i, landedAt[i], got, want)
		}
		if !destroyed[arrows[i].GetID()] {
			t.Errorf("no object_destroyed event for arrow %d", i)
		}
	}
}

func TestSplitArrow_AllThreeCanBePickedUp(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	arrows := shootSplit(t, room, "killer", openX+100, openY)
	shooter := roomPlayer(t, room, "killer")
	shooter.SetState(constants.StateArrowCount, 0)
	for _, arrow := range arrows {
		arrow.SetState(constants.StateX, openX)
		arrow.SetState(constants.StateY, openY)
		arrow.SetState(constants.StateArrowGrounded, true)
	}
	placePlayer(room, shooter, openX, openY)
	clock.Advance(testTickInterval)
	applyEvent(room, roomTick(room))
	if got := storedArrowCount(t, shooter); got != 3 {
		t.Errorf("the shooter has %d arrows, want 3", got)
	}
}

func TestSplitArrow_OnlyMiddlePassesItOn(t *testing.T) {
	t.Parallel()
	for i, want := range []string{constants.ItemKindSplit, "", ""} {
		t.Run(fmt.Sprintf("arrow %d", i), func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			arrows := shootSplit(t, room, "killer", openX-100, openY)
			placePlayer(room, roomPlayer(t, room, "killer"), 100, groundY)
			catcher := roomPlayer(t, room, "victim")
			catcher.SetState(constants.StateArrowCount, 0)
			placePlayer(room, catcher, openX, openY)
			for other, arrow := range arrows {
				if other != i {
					room.removeObject(arrow)
				}
			}
			sendFlying(room, arrows[i])
			click(room, "victim", 2, true, openX, openY)
			clock.Advance(testTickInterval)
			applyEvent(room, roomTick(room))
			if got := storedArrowCount(t, catcher); got != 1 {
				t.Fatalf("arrow %d: the catcher has %d arrows, want 1", i, got)
			}
			assertHolds(t, room, "victim", want)
		})
	}
}

func TestSplitArrow_HitByAllThree_DiesOnce(t *testing.T) {
	t.Parallel()
	for name, shielded := range map[string]bool{"no shield": false, "shield": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			victim := roomPlayer(t, room, "victim")
			if shielded {
				giveShield(t, room, "victim")
			}
			arrows := shootSplit(t, room, "killer", openX+100, openY)
			placePlayer(room, roomPlayer(t, room, "killer"), 100, groundY)
			// Just ahead of the three, so that all of them reach the victim in one tick
			placePlayer(room, victim, openX+30, openY)
			clock.Advance(testTickInterval)
			applyEvent(room, roomTick(room))

			if got := playerDead(t, victim); got == shielded {
				t.Errorf("dead: %v with shield: %v", got, shielded)
			}
			want := PlayerStats{Deaths: 1}
			wantKills := 1
			if shielded {
				want, wantKills = PlayerStats{}, 0
				for i, arrow := range arrows {
					if destroyed, _ := arrow.GetStateValue(constants.StateDestroyed); destroyed != true {
						t.Errorf("the shield did not absorb arrow %d", i)
					}
				}
			}
			assertStats(t, room, "victim", want)
			assertStats(t, room, "killer", PlayerStats{Kills: wantKills, ActionCounts: game_objects.ActionCounts{ArrowsShot: 1}})
		})
	}
}

// The arrow that lies in the place of one that hit a player lasts as long as that one would have.
func TestSplitArrow_Hit_ReplacementLastsAsTheArrowDid(t *testing.T) {
	t.Parallel()
	for name, hit := range map[string]struct {
		arrow     int
		shielded  bool
		wantLasts bool
	}{
		"middle kills":    {arrow: 0, wantLasts: true},
		"extra kills":     {arrow: 1},
		"middle shielded": {arrow: 0, shielded: true, wantLasts: true},
		"extra shielded":  {arrow: 2, shielded: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			victim := roomPlayer(t, room, "victim")
			// A respawned player could stomp the other one, which drops an arrow too
			victim.SetRespawnCondition(func() bool { return false })
			if hit.shielded {
				giveShield(t, room, "victim")
			}
			arrows := shootSplit(t, room, "killer", openX+100, openY)
			placePlayer(room, roomPlayer(t, room, "killer"), 100, groundY)
			for other, arrow := range arrows {
				if other != hit.arrow {
					room.removeObject(arrow)
				}
			}
			sendFlying(room, arrows[hit.arrow])
			placePlayer(room, victim, openX, openY)
			clock.Advance(testTickInterval)
			applyEvent(room, roomTick(room))
			// Away from the arrow, so that it does not pick it up
			placePlayer(room, victim, 700, groundY)

			dropped := func() int {
				_, grounded := usableArrows(room)
				return grounded
			}
			if got := dropped(); got != 1 {
				t.Fatalf("%d arrows lie in the room after the hit, want 1", got)
			}
			runTicks(room, clock, splitExtraLifetime-testTickInterval)
			if got := dropped(); got != 1 {
				t.Fatalf("%d arrows lie in the room before the lifetime ends, want 1", got)
			}
			runTicks(room, clock, testTickInterval)
			want := 0
			if hit.wantLasts {
				want = 1
			}
			if got := dropped(); got != want {
				t.Errorf("%d arrows lie in the room after the lifetime, want %d", got, want)
			}
		})
	}
}

func TestItemDrops_Split_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindSplit))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	assertHolds(t, room, "victim", constants.ItemKindSplit)
}

// A shot starts one shot cooldown, however many arrows it fires and whatever arrow item it spends.
func TestSplitArrow_Release_StartsOneCooldown(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		item       string
		wantArrows int
	}{
		{name: "split shot", item: constants.ItemKindSplit, wantArrows: 3},
		{name: "arrow item", item: constants.ItemKindBouncy, wantArrows: 1},
		{name: "ordinary shot", item: "", wantArrows: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			clock.Advance(testTickInterval)
			shooter := roomPlayer(t, room, "killer")
			placePlayer(room, shooter, openX, openY)
			shooter.SetState(constants.StateItem, tt.item)

			releaseAtMs := room.SimTimeMs()
			click(room, "killer", 0, true, openX+100, openY)
			click(room, "killer", 0, false, openX+100, openY)
			if got := len(roomArrows(room)); got != tt.wantArrows {
				t.Fatalf("the shot made %d arrows, want %d", got, tt.wantArrows)
			}
			cooldown, _ := shooter.GetStateValue(constants.StateShotCooldownUntil)
			if got, want := cooldown.(float64), float64(releaseAtMs+500); got != want {
				t.Errorf("shcd = %v, want %v (release time + 500 ms)", got, want)
			}

			// The next press is dropped until the cooldown ends
			clock.Advance(499 * time.Millisecond)
			click(room, "killer", 0, true, openX+100, openY)
			if shooting, _ := shooter.GetStateValue(constants.StateShooting); shooting.(bool) {
				t.Error("a press 499 ms after the shot started a charge, want it dropped")
			}
			clock.Advance(time.Millisecond)
			click(room, "killer", 0, true, openX+100, openY)
			if shooting, _ := shooter.GetStateValue(constants.StateShooting); !shooting.(bool) {
				t.Error("a press 500 ms after the shot was dropped, want a charge")
			}
		})
	}
}
