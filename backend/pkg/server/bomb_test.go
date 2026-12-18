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

const (
	// An arrow placed here by dropArrowOf lies at (openX, bombLandY) one tick later
	bombStartY = 535.0
	bombLandY  = 545.0
)

// tickUpdate runs one tick of the room and returns the update that clients get for it.
func tickUpdate(t *testing.T, room *GameRoom, clock *simclock.ManualClock) *types.GameUpdate {
	t.Helper()
	clock.Advance(testTickInterval)
	update := eventUpdate(room, roomTick(room))
	if update == nil {
		t.Fatal("the tick sent no update")
	}
	return update
}

// explosionsIn returns the data of the explosion events of an update.
func explosionsIn(update *types.GameUpdate) []map[string]interface{} {
	var explosions []map[string]interface{}
	for _, event := range update.Events {
		if event.Type == game_objects.EventExplosion {
			explosions = append(explosions, event.Data)
		}
	}
	return explosions
}

// assertExplosion checks that an update has one explosion, at (x, y).
func assertExplosion(t *testing.T, update *types.GameUpdate, x, y float64) {
	t.Helper()
	explosions := explosionsIn(update)
	if len(explosions) != 1 {
		t.Fatalf("%d explosions, want 1", len(explosions))
	}
	if e := explosions[0]; e["x"] != x || e["y"] != y || e["radius"] != 80.0 {
		t.Errorf("explosion %v, want one at (%v, %v) with radius 80", e, x, y)
	}
}

// deathsInUpdate counts the deaths of each player in an update.
func deathsInUpdate(update *types.GameUpdate) map[string]int {
	deaths := make(map[string]int)
	for _, event := range update.Events {
		if event.Type == game_objects.EventPlayerDied {
			deaths[event.Data["objectID"].(string)]++
		}
	}
	return deaths
}

func storedArrow(t *testing.T, room *GameRoom, id string) *game_objects.ArrowGameObject {
	t.Helper()
	obj, _ := room.ObjectManager.GetObject(id)
	if obj == nil {
		t.Fatalf("arrow %s is not in the room", id)
	}
	return obj.(*game_objects.ArrowGameObject)
}

// dropBombArrow puts a bomb arrow of the killer into the room that lands on the ground in
// the next tick.
func dropBombArrow(t *testing.T, room *GameRoom) {
	t.Helper()
	dropArrowOf(t, room, "bomb", "killer", constants.ItemKindBomb, openX)
}

// dropArrowOf is dropBombArrow for an arrow with a given ID, shooter, kind and x.
func dropArrowOf(t *testing.T, room *GameRoom, id, shooter, kind string, x float64) {
	t.Helper()
	placeArrow(room, id, roomPlayer(t, room, shooter), x, bombStartY, false)
	arrow := storedArrow(t, room, id)
	arrow.SetState(constants.StateKind, kind)
	arrow.SetState(constants.StateDx, 0.0)
	arrow.SetState(constants.StateDy, 500.0)
}

// click sends a press or release of a mouse button at (x, y).
func click(room *GameRoom, id string, button int, isDown bool, x, y float64) {
	applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
		"playerId": id, "isDown": isDown, "button": button, "x": x, "y": y,
	}, 1, nil))
}

// shotCooldown is the shot cooldown a release starts: a player that fires back to back waits
// this long between shots.
const shotCooldown = time.Duration(constants.ArrowShotCooldownSec * float64(time.Second))

// shoot makes a player fire an arrow at (x, y) at once, and returns it.
func shoot(t *testing.T, room *GameRoom, id string, x, y float64) *game_objects.ArrowGameObject {
	t.Helper()
	before := make(map[string]bool)
	for _, obj := range room.ObjectManager.GetAllObjects() {
		before[obj.GetID()] = true
	}
	click(room, id, 0, true, x, y)
	click(room, id, 0, false, x, y)
	for _, obj := range room.ObjectManager.GetAllObjects() {
		if arrow, ok := obj.(*game_objects.ArrowGameObject); ok && !before[arrow.GetID()] {
			return arrow
		}
	}
	t.Fatalf("%s fired no arrow", id)
	return nil
}

func arrowKind(arrow *game_objects.ArrowGameObject) interface{} {
	return arrow.GetState()[constants.StateKind]
}

func giveBomb(t *testing.T, room *GameRoom, id string) {
	t.Helper()
	roomPlayer(t, room, id).SetState(constants.StateItem, constants.ItemKindBomb)
}

func TestBombArrow_Lands_KillsWithinRadius(t *testing.T) {
	t.Parallel()
	const bystanderY = 520.0
	besideAt := func(distance float64) float64 {
		return math.Sqrt(distance*distance - (bombLandY-bystanderY)*(bombLandY-bystanderY))
	}
	tests := []struct {
		name     string
		x, y     float64
		wantDead bool
	}{
		{name: "79 px right", x: openX + besideAt(79), y: bystanderY, wantDead: true},
		{name: "79 px left", x: openX - besideAt(79), y: bystanderY, wantDead: true},
		{name: "81 px right", x: openX + besideAt(81), y: bystanderY},
		{name: "81 px above", x: openX, y: bombLandY - 81},
		{name: "through the ground", x: openX, y: bombLandY + 75, wantDead: true},
		// Where an ordinary arrow would be picked up
		{name: "on the arrow", x: openX - 15, y: bystanderY, wantDead: true},
	}
	for _, tt := range tests {
		for _, arrowFirst := range []bool{false, true} {
			name := tt.name
			if arrowFirst {
				name += ", arrow handles the tick first"
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()
				room, clock := newManualClockRoom(t, nil)
				if arrowFirst {
					room.RemovePlayer("victim")
					dropBombArrow(t, room)
					joinAt(t, room, "victim", tt.x, tt.y)
				} else {
					dropBombArrow(t, room)
				}
				victim := roomPlayer(t, room, "victim")
				placePlayer(room, victim, tt.x, tt.y)
				victim.SetState(constants.StateArrowCount, 3)

				update := tickUpdate(t, room, clock)

				assertExplosion(t, update, openX, bombLandY)
				wantArrows, wantStats, wantKills, wantGrounded := 3, PlayerStats{}, 0, 1
				if tt.wantDead {
					wantArrows, wantStats, wantKills, wantGrounded = 2, PlayerStats{Deaths: 1}, 1, 2
				}
				if got := playerDead(t, victim); got != tt.wantDead {
					t.Errorf("dead = %v, want %v", got, tt.wantDead)
				}
				if got := storedArrowCount(t, victim); got != wantArrows {
					t.Errorf("the victim has %d arrows, want %d", got, wantArrows)
				}
				assertStats(t, room, "victim", wantStats)
				assertStats(t, room, "killer", PlayerStats{Kills: wantKills})

				// The bomb arrow lies there as an ordinary one, next to the dropped one
				state := update.ObjectStates["bomb"]
				if state[constants.StateKind] != "" || state[constants.StateArrowGrounded] != true {
					t.Errorf("the update has state %v for the arrow, want an ordinary landed one", state)
				}
				if flying, grounded := usableArrows(room); flying != 0 || grounded != wantGrounded {
					t.Errorf("%d arrows flying and %d landed, want 0 and %d", flying, grounded, wantGrounded)
				}

				// It explodes only once, and can be picked up
				picker := joinAt(t, room, "picker", openX, 100)
				picker.SetState(constants.StateArrowCount, 0)
				for range 3 {
					placePlayer(room, picker, openX, bystanderY)
					if update := tickUpdate(t, room, clock); len(explosionsIn(update)) != 0 {
						t.Error("the arrow exploded again")
					}
				}
				if got := storedArrowCount(t, picker); got == 0 {
					t.Error("nobody can pick up the landed arrow")
				}
			})
		}
	}
}

func TestBombArrow_HitsPlayer_ExplodesOnce(t *testing.T) {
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
			// Distances are from the centre of the player it hits, not from the arrow
			joinAt(t, room, "victim", openX, openY)
			joinAt(t, room, "near", openX+79, openY)
			joinAt(t, room, "far", openX-81, openY)
			if !arrowFirst {
				addArrow()
			}

			update := tickUpdate(t, room, clock)

			assertExplosion(t, update, openX, openY)
			if deaths := deathsInUpdate(update); len(deaths) != 2 || deaths["victim"] != 1 || deaths["near"] != 1 {
				t.Errorf("deaths = %v, want one each of victim and near", deaths)
			}
			assertStats(t, room, "killer", PlayerStats{Kills: 2})
			assertStats(t, room, "victim", PlayerStats{Deaths: 1})
			assertStats(t, room, "far", PlayerStats{})
			// The arrow that hit is used up and replaces the one its victim drops. The blast
			// uses up none
			if got := storedArrowCount(t, roomPlayer(t, room, "victim")); got != constants.PlayerStartingArrows {
				t.Errorf("the player that was hit has %d arrows, want %d", got, constants.PlayerStartingArrows)
			}
			if got := storedArrowCount(t, roomPlayer(t, room, "near")); got != constants.PlayerStartingArrows-1 {
				t.Errorf("the player in the blast has %d arrows, want %d", got, constants.PlayerStartingArrows-1)
			}
			if flying, grounded := usableArrows(room); flying != 0 || grounded != 2 {
				t.Errorf("%d arrows flying and %d landed, want 0 and 2", flying, grounded)
			}

			for range 5 {
				update := tickUpdate(t, room, clock)
				if len(explosionsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
					t.Error("the arrow exploded or killed again")
				}
			}
		})
	}
}

func TestBombArrow_TwoBlastsAtOnce_FirstArrowKills(t *testing.T) {
	t.Parallel()
	for _, shooters := range [][2]string{{"killer", "second"}, {"second", "killer"}} {
		t.Run(shooters[0]+" first", func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			joinAt(t, room, "second", openX, 100)
			victim := roomPlayer(t, room, "victim")
			placePlayer(room, victim, openX, 520)
			dropArrowOf(t, room, "first", shooters[0], constants.ItemKindBomb, openX-50)
			dropArrowOf(t, room, "later", shooters[1], constants.ItemKindBomb, openX+50)

			update := tickUpdate(t, room, clock)

			if got := len(explosionsIn(update)); got != 2 {
				t.Errorf("%d explosions, want 2", got)
			}
			if deaths := deathsInUpdate(update); len(deaths) != 1 || deaths["victim"] != 1 {
				t.Errorf("deaths = %v, want one of the victim", deaths)
			}
			if got := storedArrowCount(t, victim); got != constants.PlayerStartingArrows-1 {
				t.Errorf("the victim has %d arrows, want %d", got, constants.PlayerStartingArrows-1)
			}
			assertStats(t, room, "victim", PlayerStats{Deaths: 1})
			assertStats(t, room, shooters[0], PlayerStats{Kills: 1})
			assertStats(t, room, shooters[1], PlayerStats{})
		})
	}
}

func TestBombArrow_OwnBlast_NoKillCredit(t *testing.T) {
	t.Parallel()

	t.Run("shooter beside its arrow", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		placePlayer(room, roomPlayer(t, room, "killer"), openX-50, 520)
		placePlayer(room, roomPlayer(t, room, "victim"), openX+50, 520)
		dropBombArrow(t, room)

		update := tickUpdate(t, room, clock)

		if deaths := deathsInUpdate(update); deaths["killer"] != 1 || deaths["victim"] != 1 {
			t.Errorf("deaths = %v, want one each", deaths)
		}
		assertStats(t, room, "killer", PlayerStats{Kills: 1, Deaths: 1, SelfKills: 1})
		assertStats(t, room, "victim", PlayerStats{Deaths: 1})
	})

	t.Run("shooter dead already", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		killer := roomPlayer(t, room, "killer")
		placePlayer(room, killer, openX-50, 520)
		killer.SetState(constants.StateDead, true)
		placePlayer(room, roomPlayer(t, room, "victim"), openX+50, 520)
		dropBombArrow(t, room)

		tickUpdate(t, room, clock)

		assertStats(t, room, "killer", PlayerStats{Kills: 1})
		assertStats(t, room, "victim", PlayerStats{Deaths: 1})
	})
}

// A round counts its living players only after the blasts of the tick.
func TestBombArrow_LastTwoInOneBlast_RoundIsDraw(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithRounds(3))
	m := &matchTest{t: t, room: room, clock: clock}
	m.tick(0)
	m.playRound(1)
	placePlayer(room, roomPlayer(t, room, "killer"), openX-50, 520)
	placePlayer(room, roomPlayer(t, room, "victim"), openX+50, 520)
	dropBombArrow(t, room)

	update := tickUpdate(t, room, clock)

	m.assertPhase(types.MatchPhaseRoundOver, 1)
	m.assertWinner("")
	m.assertWins(map[string]int{})
	// The full update of the new phase carries the explosion too
	assertExplosion(t, update, openX, bombLandY)
}

func TestBomb_OneShotOnly(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	holder := roomPlayer(t, room, "killer")
	// Hold the player in place, so that it fires from the open
	tick := func(d time.Duration) {
		for elapsed := time.Duration(0); elapsed < d; elapsed += testTickInterval {
			clock.Advance(testTickInterval)
			applyEvent(room, roomTick(room))
			placePlayer(room, holder, openX, openY)
		}
	}
	tick(testTickInterval)
	giveBomb(t, room, "killer")

	// Cancel
	click(room, "killer", 0, true, openX+100, openY)
	tick(100 * time.Millisecond)
	click(room, "killer", 2, true, openX+100, openY)
	click(room, "killer", 0, false, openX+100, openY)
	assertHolds(t, room, "killer", constants.ItemKindBomb)

	// Break, and wait for the end of the shot cooldown
	click(room, "killer", 0, true, openX+100, openY)
	tick(1900 * time.Millisecond)
	click(room, "killer", 0, false, openX+100, openY)
	assertHolds(t, room, "killer", constants.ItemKindBomb)
	if got := storedArrowCount(t, holder); got != constants.PlayerStartingArrows {
		t.Fatalf("%d arrows before the first shot, want %d", got, constants.PlayerStartingArrows)
	}
	tick(time.Second)

	if kind := arrowKind(shoot(t, room, "killer", openX+100, openY)); kind != constants.ItemKindBomb {
		t.Errorf("the first arrow has kind %q, want a bomb arrow", kind)
	}
	assertHolds(t, room, "killer", "")
	if got := storedArrowCount(t, holder); got != constants.PlayerStartingArrows-1 {
		t.Errorf("%d arrows after the bomb arrow, want %d", got, constants.PlayerStartingArrows-1)
	}
	clock.Advance(shotCooldown)
	if kind := arrowKind(shoot(t, room, "killer", openX+100, openY)); kind != "" {
		t.Errorf("the second arrow has kind %q, want an ordinary one", kind)
	}
	// Each counts as one shot, and the cancelled and the broken one as none
	assertStats(t, room, "killer", PlayerStats{ActionCounts: game_objects.ActionCounts{ArrowsShot: 2}})
}

func TestBombArrow_Caught_MovesToCatcher(t *testing.T) {
	t.Parallel()
	for name, catcherHolds := range map[string]string{"empty-handed": "", "with a bomb already": constants.ItemKindBomb} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			catcher := roomPlayer(t, room, "victim")
			placePlayer(room, catcher, openX, openY)
			catcher.SetState(constants.StateItem, catcherHolds)
			joinAt(t, room, "bystander", openX+50, openY)
			placeArrow(room, "bomb", roomPlayer(t, room, "killer"), openX-35, openY, false)
			storedArrow(t, room, "bomb").SetState(constants.StateKind, constants.ItemKindBomb)
			click(room, "victim", 2, true, openX, openY)

			for range 5 {
				update := tickUpdate(t, room, clock)
				if len(explosionsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
					t.Error("the caught arrow exploded or killed")
				}
			}
			assertHolds(t, room, "victim", constants.ItemKindBomb)

			// Straight down at the ground, far from the catcher
			placePlayer(room, catcher, openX, openY)
			shoot(t, room, "victim", openX, openY+100)
			assertHolds(t, room, "victim", "")
			explosions := 0
			for range 100 {
				placePlayer(room, catcher, openX, openY)
				explosions += len(explosionsIn(tickUpdate(t, room, clock)))
			}
			if explosions != 1 {
				t.Errorf("%d explosions after the catcher's shot, want 1", explosions)
			}
			assertStats(t, room, "victim", PlayerStats{ActionCounts: game_objects.ActionCounts{Catches: 1, ArrowsShot: 1}})
		})
	}
}

func TestBombArrow_LeavesRoom_NoBlast(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	placeArrow(room, "bomb", roomPlayer(t, room, "killer"), openX, openY, false)
	arrow := storedArrow(t, room, "bomb")
	arrow.SetState(constants.StateKind, constants.ItemKindBomb)
	// Far enough in one tick to miss the room's wrap
	arrow.SetState(constants.StateX, 850.0)
	arrow.SetState(constants.StateDx, 10_000.0)
	placePlayer(room, roomPlayer(t, room, "victim"), 840, openY+50)

	for range 2 {
		if update := tickUpdate(t, room, clock); len(explosionsIn(update)) != 0 || len(deathsInUpdate(update)) != 0 {
			t.Error("the arrow exploded")
		}
	}
	if obj, _ := room.ObjectManager.GetObject("bomb"); obj != nil {
		t.Error("the arrow is still in the room")
	}
}

// In a late tick an arrow can fly through a player that has handled the tick before it, and
// land behind. That player finds out one tick later, and the bomb waits for it.
func TestBombArrow_LongMove_PlayerOnItStillDecides(t *testing.T) {
	t.Parallel()
	const victimY = 300.0
	tests := []struct {
		name     string
		aside    float64 // how far to the side of the arrow's way the player is
		catches  bool
		wantDead bool
	}{
		{name: "hit", wantDead: true},
		{name: "caught", catches: true},
		{name: "missed", aside: 100},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			victim := roomPlayer(t, room, "victim")
			placeArrow(room, "bomb", roomPlayer(t, room, "killer"), openX, 250, false)
			arrow := storedArrow(t, room, "bomb")
			arrow.SetState(constants.StateKind, constants.ItemKindBomb)
			arrow.SetState(constants.StateDx, 0.0)
			arrow.SetState(constants.StateDy, 800.0)
			// Too late for the arrow, which has not moved since, to come down in short moves
			clock.Advance(400 * time.Millisecond)
			placePlayer(room, victim, openX+tt.aside, victimY)
			if tt.catches {
				click(room, "victim", 2, true, openX, victimY)
			}

			late := tickUpdate(t, room, clock)
			if arrow.GetState()[constants.StateArrowGrounded] != true {
				t.Fatal("the arrow has not landed in the late tick")
			}
			if len(explosionsIn(late)) != 0 || len(deathsInUpdate(late)) != 0 {
				t.Fatal("the bomb did not wait for the player")
			}
			placePlayer(room, victim, openX+tt.aside, victimY)
			next := tickUpdate(t, room, clock)

			if got := playerDead(t, victim); got != tt.wantDead {
				t.Errorf("dead = %v, want %v", got, tt.wantDead)
			}
			switch {
			case tt.catches:
				assertHolds(t, room, "victim", constants.ItemKindBomb)
				if len(explosionsIn(next)) != 0 {
					t.Error("the caught arrow exploded")
				}
			case tt.wantDead:
				assertExplosion(t, next, openX, victimY)
			default:
				assertExplosion(t, next, openX, arrow.GetState()[constants.StateY].(float64))
				// The arrow's own tick changed nothing, but clients must learn that it is
				// no bomb any more
				state, sent := next.ObjectStates["bomb"]
				if !sent || state[constants.StateKind] != "" || state[constants.StateArrowGrounded] != true {
					t.Errorf("the update has state %v for the arrow (sent: %v), want an ordinary landed one", state, sent)
				}
			}
		})
	}
}
