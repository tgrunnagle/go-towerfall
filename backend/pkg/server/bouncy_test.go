package server

import (
	"fmt"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
)

// placeBouncyArrow puts a bouncy arrow of shooter into the room that flies level from (x, openY).
func placeBouncyArrow(t *testing.T, room *GameRoom, shooter string, x, dx float64) *game_objects.ArrowGameObject {
	t.Helper()
	placeArrow(room, "bouncy", roomPlayer(t, room, shooter), x, openY, false)
	arrow := storedArrow(t, room, "bouncy")
	arrow.SetState(constants.StateKind, constants.ItemKindBouncy)
	arrow.SetState(constants.StateDx, dx)
	arrow.SetState(constants.StateDy, 0.0)
	return arrow
}

// addWall puts a wall 100 px to the right of (openX, openY) into the room.
func addWall(room *GameRoom) {
	const left = openX + 100
	room.addObject(game_objects.NewBlockGameObject("wall", []*geo.Point{
		geo.NewPoint(left, 0), geo.NewPoint(left+20, 0), geo.NewPoint(left+20, 400), geo.NewPoint(left, 400),
	}))
}

func TestBouncyArrow_HitsShooterAfterBounce(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{testTickInterval, 250 * time.Millisecond} {
		for _, arrowFirst := range []bool{false, true} {
			t.Run(fmt.Sprintf("at %v ticks, arrow first %v", tick, arrowFirst), func(t *testing.T) {
				t.Parallel()
				room, clock := newManualClockRoom(t, nil)
				addWall(room)
				if arrowFirst {
					// Objects handle a tick in the order they entered the room
					joinAt(t, room, "source", 100, 100)
					arrow := placeBouncyArrow(t, room, "source", openX, 800)
					room.RemovePlayer("killer")
					arrow.SourcePlayer = joinAt(t, room, "killer", openX, openY)
				} else {
					placeBouncyArrow(t, room, "killer", openX, 800)
				}
				arrow := storedArrow(t, room, "bouncy")
				shooter := roomPlayer(t, room, "killer")

				deadAt := -1
				for i := 0; i < 20 && deadAt < 0; i++ {
					placePlayer(room, shooter, openX, openY)
					clock.Advance(tick)
					update := eventUpdate(room, roomTick(room))
					bounced := arrow.GetState()[constants.StateBounces] != nil
					if playerDead(t, shooter) {
						deadAt = i
						if !bounced {
							t.Error("the arrow hit its shooter before it bounced")
						}
						for _, event := range update.Events {
							if event.Type == game_objects.EventPlayerDied && event.Data["killerID"] != "killer" {
								t.Errorf("death %v, want it by the shooter itself", event.Data)
							}
						}
					}
				}
				if deadAt < 0 {
					t.Fatal("the arrow did not hit its shooter on its way back")
				}
				assertStats(t, room, "killer", PlayerStats{Deaths: 1, SelfKills: 1})
				// The arrow is used up, and the dead player dropped one of its own
				if flying, grounded := usableArrows(room); flying != 0 || grounded != 1 {
					t.Errorf("%d arrows flying and %d landed, want 0 and 1", flying, grounded)
				}
			})
		}
	}
}

// Without the wall nothing sends the arrow back.
func TestBouncyArrow_BeforeBounce_SparesShooter(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{testTickInterval, 250 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			shooter := roomPlayer(t, room, "killer")
			placeBouncyArrow(t, room, "killer", openX-60, 800)
			for range 2 {
				placePlayer(room, shooter, openX, openY)
				clock.Advance(tick)
				applyEvent(room, roomTick(room))
			}
			if playerDead(t, shooter) {
				t.Error("the arrow killed its shooter without a bounce")
			}
		})
	}
}

func TestBouncyArrow_AfterBounce_KillsOthersWithCredit(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	addWall(room)
	victim := roomPlayer(t, room, "victim")
	// It starts between the victim and the wall, so it hits the victim only on its way back
	placeBouncyArrow(t, room, "killer", openX+40, 800)
	for range 20 {
		placePlayer(room, victim, openX, openY)
		clock.Advance(testTickInterval)
		applyEvent(room, roomTick(room))
	}
	assertStats(t, room, "victim", PlayerStats{Deaths: 1})
	assertStats(t, room, "killer", PlayerStats{Kills: 1})
}

func TestBouncyArrow_ShooterCatchesIt(t *testing.T) {
	t.Parallel()
	for _, tick := range []time.Duration{testTickInterval, 100 * time.Millisecond} {
		t.Run(tick.String(), func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			addWall(room)
			shooter := roomPlayer(t, room, "killer")
			shooter.SetState(constants.StateArrowCount, 1)
			placePlayer(room, shooter, openX, openY)
			placeBouncyArrow(t, room, "killer", openX+75, 800)
			for elapsed := time.Duration(0); elapsed < 200*time.Millisecond; elapsed += tick {
				placePlayer(room, shooter, openX, openY)
				clock.Advance(tick)
				applyEvent(room, roomTick(room))
				if elapsed == 0 {
					// The first tick takes the arrow to the wall and back off it
					click(room, "killer", 2, true, openX, openY)
				}
			}
			if playerDead(t, shooter) {
				t.Fatal("the arrow killed its shooter in its catch window")
			}
			if got := storedArrowCount(t, shooter); got != 2 {
				t.Errorf("the shooter has %d arrows, want 2", got)
			}
			assertHolds(t, room, "killer", constants.ItemKindBouncy)
			assertStats(t, room, "killer", PlayerStats{ActionCounts: game_objects.ActionCounts{Catches: 1}})
		})
	}
}

func TestBouncyArrow_FiredByHolder_OneShotOnly(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	clock.Advance(testTickInterval)
	placePlayer(room, roomPlayer(t, room, "killer"), openX, openY)
	roomPlayer(t, room, "killer").SetState(constants.StateItem, constants.ItemKindBouncy)
	for i, want := range []string{constants.ItemKindBouncy, ""} {
		if i > 0 {
			clock.Advance(shotCooldown)
		}
		if got := arrowKind(shoot(t, room, "killer", openX+100, openY)); got != want {
			t.Errorf("arrow %d has kind %q, want %q", i+1, got, want)
		}
	}
	assertHolds(t, room, "killer", "")
}

func TestItemDrops_Bouncy_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBouncy))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	assertHolds(t, room, "victim", constants.ItemKindBouncy)
}
