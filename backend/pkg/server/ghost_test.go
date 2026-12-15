package server

import (
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
)

// placeGhostArrow puts a ghost arrow of shooter into the room at (x, y) with velocity (dx, dy).
func placeGhostArrow(t *testing.T, room *GameRoom, shooter string, x, y, dx, dy float64) *game_objects.ArrowGameObject {
	t.Helper()
	placeArrow(room, "ghost", roomPlayer(t, room, shooter), x, y, false)
	arrow := storedArrow(t, room, "ghost")
	arrow.SetState(constants.StateKind, constants.ItemKindGhost)
	arrow.SetState(constants.StateDx, dx)
	arrow.SetState(constants.StateDy, dy)
	return arrow
}

func addBlock(room *GameRoom, id string, left, top, right, bottom float64) {
	room.addObject(game_objects.NewBlockGameObject(id, []*geo.Point{
		geo.NewPoint(left, top), geo.NewPoint(right, top), geo.NewPoint(right, bottom), geo.NewPoint(left, bottom),
	}))
}

func TestGhostArrow_ThroughWall_Kills(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{testTickInterval, 250 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			addWall(room)
			victim := roomPlayer(t, room, "victim")
			// The wall is between the arrow and the victim
			placeGhostArrow(t, room, "killer", openX, openY, 800, 0)
			for range 20 {
				placePlayer(room, victim, openX+160, openY)
				clock.Advance(tick)
				applyEvent(room, roomTick(room))
				if playerDead(t, victim) {
					break
				}
			}
			assertStats(t, room, "victim", PlayerStats{Deaths: 1})
			assertStats(t, room, "killer", PlayerStats{Kills: 1})
		})
	}
}

// The arrow is thrown up so that it is back at its height after 2 s, inside a thick block. On
// its way there it crosses a wall, and below the thick block lies the floor of the map.
func TestGhostArrow_Expires_OutsideBlocks(t *testing.T) {
	t.Parallel()
	const (
		startX, startY = 100.0, 450.0
		blockBottom    = 520.0
		floorTop       = 560.0 // of the floor of the room's map
	)
	room, clock := newManualClockRoom(t, nil)
	arrow := placeGhostArrow(t, room, "killer", startX, startY, 200, -400)
	addBlock(room, "wall", 200, 0, 220, blockBottom)
	addBlock(room, "thick", 440, 380, 580, blockBottom)
	for _, id := range []string{"killer", "victim"} {
		placePlayer(room, roomPlayer(t, room, id), 700, 100)
	}

	var solidAfter time.Duration
	for elapsed := testTickInterval; elapsed <= 3*time.Second; elapsed += testTickInterval {
		clock.Advance(testTickInterval)
		applyEvent(room, roomTick(room))
		state := arrow.GetState()
		x, y := state[constants.StateX].(float64), state[constants.StateY].(float64)
		grounded := state[constants.StateArrowGrounded].(bool)
		if state[constants.StateKind] == constants.ItemKindGhost {
			if grounded {
				t.Fatalf("a ghost landed at (%v, %v) after %v", x, y, elapsed)
			}
			if elapsed > 2*time.Second && y > blockBottom {
				t.Fatalf("still a ghost below the block, at (%v, %v) after %v", x, y, elapsed)
			}
			continue
		}
		if solidAfter == 0 {
			solidAfter = elapsed
			if y <= blockBottom {
				t.Errorf("turned solid at (%v, %v), before it left the thick block", x, y)
			}
		}
		if grounded {
			break
		}
	}
	if solidAfter <= 2*time.Second {
		t.Errorf("turned solid after %v, want later than 2s, when it was inside the thick block", solidAfter)
	}
	state := arrow.GetState()
	if y := state[constants.StateY].(float64); !state[constants.StateArrowGrounded].(bool) || y < floorTop-constants.ArrowLengthPx || y > floorTop {
		t.Errorf("state %v, want it landed on the floor", state)
	}
}

func TestGhostArrow_FiredByHolder_CaughtWhileGhost_PassesItem(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	clock.Advance(testTickInterval)
	placePlayer(room, roomPlayer(t, room, "killer"), openX, openY)
	roomPlayer(t, room, "killer").SetState(constants.StateItem, constants.ItemKindGhost)
	arrow := shoot(t, room, "killer", openX+100, openY)
	if kind := arrowKind(arrow); kind != constants.ItemKindGhost {
		t.Fatalf("the arrow has kind %q, want a ghost", kind)
	}
	assertHolds(t, room, "killer", "")

	victim := roomPlayer(t, room, "victim")
	click(room, "victim", 2, true, openX, openY)
	for range 5 {
		x := arrow.GetState()[constants.StateX].(float64)
		y := arrow.GetState()[constants.StateY].(float64)
		placePlayer(room, victim, x+30, y)
		clock.Advance(testTickInterval)
		applyEvent(room, roomTick(room))
	}
	if playerDead(t, victim) {
		t.Fatal("the arrow killed a player in its catch window")
	}
	assertHolds(t, room, "victim", constants.ItemKindGhost)
}

func TestItemDrops_Ghost_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindGhost))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	assertHolds(t, room, "victim", constants.ItemKindGhost)
}
