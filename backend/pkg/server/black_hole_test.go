package server

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

// Where a loose arrow lies on the ground of the flat test map; a player rests there at groundY
const groundArrowY = bombLandY

// besideHole returns the x at which a player that rests on the ground is so many px from a
// black hole from landHole, to its right, or to its left with a negative distance.
func besideHole(distance float64) float64 {
	offset := math.Sqrt(distance*distance - (bombLandY-groundY)*(bombLandY-groundY))
	return openX + math.Copysign(offset, distance)
}

// holeDistance returns how far a player's centre is from a black hole from landHole.
func holeDistance(player *game_objects.PlayerGameObject) float64 {
	return holeDistanceFrom(player, openX, bombLandY)
}

// holeDistanceFrom returns how far a player's centre is from (x, y).
func holeDistanceFrom(player *game_objects.PlayerGameObject, x, y float64) float64 {
	px, py, _ := player.Location()
	return math.Hypot(px-x, py-y)
}

// fallIn returns how far a player at rest falls in d, with no pull.
func fallIn(d time.Duration) float64 {
	const gravity = constants.PlayerGravityMetersPerSec2 * constants.PxPerMeter
	return gravity * d.Seconds() * d.Seconds() / 2
}

// arrowSlideStep is the longest step of an arrow sliding towards a black hole.
func arrowSlideStep() float64 {
	return constants.ArrowGroundedRadiusPx / 2
}

// landHole makes a black hole arrow of the killer land at (openX, bombLandY), in one tick, and
// checks that the hole is open.
func landHole(t *testing.T, room *GameRoom, clock *simclock.ManualClock) *game_objects.ArrowGameObject {
	t.Helper()
	dropArrowOf(t, room, "hole", "killer", constants.ItemKindBlackHole, openX)
	arrow := storedArrow(t, room, "hole")
	tickUpdate(t, room, clock)
	assertOpenHole(t, arrow.GetState())
	return arrow
}

// assertOpenHole checks that an arrow's state is that of an open black hole.
func assertOpenHole(t *testing.T, state map[string]interface{}) {
	t.Helper()
	if state[constants.StateKind] != constants.ItemKindBlackHole || state[constants.StateArrowGrounded] != true ||
		state[constants.StateReach] != constants.BlackHoleReachPx {
		t.Fatalf("the arrow has state %v, want an open black hole", state)
	}
}

// assertClosedHole checks that an arrow's state is that of an ordinary landed arrow at (x, y).
func assertClosedHole(t *testing.T, state map[string]interface{}, x, y float64) {
	t.Helper()
	if state[constants.StateKind] != "" || state[constants.StateArrowGrounded] != true || state[constants.StateReach] != 0.0 ||
		state[constants.StateX] != x || state[constants.StateY] != y {
		t.Errorf("the arrow has state %v, want an ordinary landed one at (%v, %v)", state, x, y)
	}
}

// arrowXY returns where an arrow is stored.
func arrowXY(arrow *game_objects.ArrowGameObject) [2]float64 {
	x, _ := arrow.GetStateValue(constants.StateX)
	y, _ := arrow.GetStateValue(constants.StateY)
	return [2]float64{x.(float64), y.(float64)}
}

// placeLooseArrow puts a landed arrow with no kind of the killer at (x, y).
func placeLooseArrow(t *testing.T, room *GameRoom, id string, x, y float64) *game_objects.ArrowGameObject {
	t.Helper()
	placeArrow(room, id, roomPlayer(t, room, "killer"), x, y, true)
	return storedArrow(t, room, id)
}

// openHoleAt puts a landed black hole arrow of the killer at (x, y), which the next tick opens.
func openHoleAt(t *testing.T, room *GameRoom, id string, x, y float64) *game_objects.ArrowGameObject {
	t.Helper()
	arrow := placeLooseArrow(t, room, id, x, y)
	arrow.SetState(constants.StateKind, constants.ItemKindBlackHole)
	return arrow
}

// addPost puts a block from x to x+20 on the ground, up to top.
func addPost(room *GameRoom, id string, x, top float64) {
	room.addObject(game_objects.NewBlockGameObject(id, []*geo.Point{
		geo.NewPoint(x, top), geo.NewPoint(x+20, top), geo.NewPoint(x+20, 560), geo.NewPoint(x, 560),
	}))
}

// sideline makes the room's two first players dead for good, so that they do not fall where
// the test's players go.
func sideline(t *testing.T, room *GameRoom) {
	t.Helper()
	for _, id := range []string{"killer", "victim"} {
		roomPlayer(t, room, id).StartDead()
	}
}

// quietPullTicks runs ticks for d of sim time, fails the test if anybody dies, and calls check,
// if not nil, after each.
func quietPullTicks(t *testing.T, room *GameRoom, clock *simclock.ManualClock, d time.Duration, check func()) *types.GameUpdate {
	t.Helper()
	var update *types.GameUpdate
	for elapsed := time.Duration(0); elapsed < d; elapsed += testTickInterval {
		update = tickUpdate(t, room, clock)
		if deaths := deathsInUpdate(update); len(deaths) != 0 {
			t.Fatalf("deaths %v %v into the wait: a black hole kills nobody", deaths, elapsed+testTickInterval)
		}
		if check != nil {
			check()
		}
	}
	return update
}

func TestBlackHole_PullsPlayersInReach(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	// The shooter too
	killer := roomPlayer(t, room, "killer")
	placePlayer(room, killer, besideHole(150), groundY)
	victim := roomPlayer(t, room, "victim")
	placePlayer(room, victim, besideHole(-120), groundY)
	joinAt(t, room, "outside", besideHole(-205), groundY)
	dead := joinAt(t, room, "dead", besideHole(100), groundY-100)
	dead.SetState(constants.StateDead, true)
	landHole(t, room, clock)

	starts := map[string][2]float64{}
	for _, id := range []string{"killer", "victim", "outside", "dead"} {
		starts[id] = storedXY(t, room, id)
	}
	// None enters the ground, which the pull towards the hole presses them into
	inBlock := func() {
		for _, player := range []*game_objects.PlayerGameObject{killer, victim} {
			if x, y, _ := player.Location(); y > groundY+1e-6 {
				t.Fatalf("%s at (%v, %v) is inside the ground", player.GetID(), x, y)
			}
		}
	}
	quietPullTicks(t, room, clock, 400*time.Millisecond, inBlock)

	for _, id := range []string{"killer", "victim"} {
		before, after := starts[id], storedXY(t, room, id)
		if math.Abs(after[0]-openX) >= math.Abs(before[0]-openX)-10 {
			t.Errorf("%s went from x %v to x %v, want it pulled towards the hole at %v", id, before[0], after[0], openX)
		}
	}
	// Nearer (120 px against 150 px), pulled harder
	if moved, movedFar := math.Abs(storedXY(t, room, "victim")[0]-starts["victim"][0]), math.Abs(storedXY(t, room, "killer")[0]-starts["killer"][0]); moved <= movedFar {
		t.Errorf("the player 120 px away moved %v px, the one 150 px away %v px: want the nearer one pulled harder", moved, movedFar)
	}
	for _, id := range []string{"outside", "dead"} {
		if got := storedXY(t, room, id); got != starts[id] {
			t.Errorf("%s moved from %v to %v, want it left alone", id, starts[id], got)
		}
	}

	t.Run("above the hole", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		sideline(t, room)
		above := joinAt(t, room, "above", openX+20, bombLandY-150)
		landHole(t, room, clock)
		fell := 0.0
		quietPullTicks(t, room, clock, 300*time.Millisecond, nil)
		if _, y, _ := above.Location(); y <= bombLandY-150+fallIn(300*time.Millisecond) {
			t.Errorf("the player above the hole fell to y %v, want it pulled down faster than it falls (to y %v)", y, bombLandY-150+fallIn(300*time.Millisecond))
		}
		quietPullTicks(t, room, clock, 700*time.Millisecond, func() {
			x, y, _ := above.Location()
			if y > groundY+1e-6 {
				t.Fatalf("the player at (%v, %v) is inside the ground", x, y)
			}
			fell = math.Max(fell, y)
		})
		if got := storedXY(t, room, "above"); fell != groundY || math.Abs(got[0]-openX) >= 40 {
			t.Errorf("the player above the hole is at %v, want it at the hole and stopped by the ground", got)
		}
	})

	t.Run("behind a block", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		sideline(t, room)
		addPost(room, "post", openX-80, 460)
		blocked := joinAt(t, room, "blocked", openX-80-50, groundY)
		landHole(t, room, clock)
		quietPullTicks(t, room, clock, time.Second, func() {
			if x, y, _ := blocked.Location(); y > groundY+1e-6 || x > openX-80-20+1e-6 {
				t.Fatalf("the player at (%v, %v) is inside a block", x, y)
			}
		})
		if x, _, _ := blocked.Location(); math.Abs(x-(openX-80-20)) > 1e-6 {
			t.Errorf("the player behind the post is at x %v, want it pressed against the post at %v", x, openX-80-20)
		}
	})
}

func TestBlackHole_PullAddsToKeys(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		distance float64
		key      string
		// want says where it ends up: out of reach, in reach, or nearer than it started
		want string
	}{
		// A key event sets dx to what the keys ask for. It must not drop the pull
		"no key held, key events": {distance: 150, key: "", want: "nearer"},
		"walking towards it":      {distance: 150, key: "A", want: "nearer"},
		"fighting it at the edge": {distance: 190, key: "D", want: "out"},
		"fighting it on the left": {distance: -190, key: "A", want: "out"},
		// Walking holds a player where the pull is as fast as walking, 150 px out
		"walking out of the inner half": {distance: 60, key: "D", want: "in"},
		"walking out of the outer half": {distance: 120, key: "D", want: "in"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			sideline(t, room)
			player := joinAt(t, room, "player", besideHole(tt.distance), groundY)
			landHole(t, room, clock)
			start := holeDistance(player)
			if tt.key != "" {
				pressKey(room, "player", tt.key)
			}
			for range 25 {
				if tt.key == "" {
					pressKey(room, "player", "A")
					releaseKey(room, "player", "A")
				}
				quietPullTicks(t, room, clock, testTickInterval, nil)
			}
			end := holeDistance(player)
			if ok := map[string]bool{
				"out":    end > constants.BlackHoleReachPx,
				"in":     end <= constants.BlackHoleReachPx,
				"nearer": end < start,
			}[tt.want]; !ok {
				t.Errorf("the player went from %v px to %v px from the hole, want it %s", start, end, tt.want)
			}
		})
	}
}

func TestBlackHole_DashEscapes(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		distance float64
		key      string
		// drift is how long the hole pulls the player before it dashes
		drift time.Duration
	}{
		"from the middle of the reach":    {distance: 101, key: "D"},
		"to the left":                     {distance: -101, key: "A"},
		"after a pull at the edge":        {distance: 199, key: "D", drift: 600 * time.Millisecond},
		"after a pull halfway out":        {distance: 160, key: "D", drift: 300 * time.Millisecond},
		"after a pull, to the left":       {distance: -170, key: "A", drift: 300 * time.Millisecond},
		"from the edge of the reach":      {distance: 199, key: "D"},
		"from just inside the outer half": {distance: 100.5, key: "D"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			sideline(t, room)
			player := joinAt(t, room, "player", besideHole(tt.distance), groundY)
			landHole(t, room, clock)
			quietPullTicks(t, room, clock, tt.drift, nil)
			if d := holeDistance(player); d < constants.BlackHoleReachPx/2 || d > constants.BlackHoleReachPx {
				t.Fatalf("the player is %v px from the hole before its dash, want it in the outer half of the reach", d)
			}

			pressKey(room, "player", tt.key)
			pressKey(room, "player", "SPACE")
			out := false
			for elapsed := time.Duration(0); elapsed < 500*time.Millisecond; elapsed += testTickInterval {
				quietPullTicks(t, room, clock, testTickInterval, nil)
				out = out || holeDistance(player) > constants.BlackHoleReachPx
			}
			if d := holeDistance(player); !out || d <= constants.BlackHoleReachPx {
				t.Errorf("the player is %v px from the hole 0.5 s after its dash, want it out of reach and staying out", d)
			}
		})
	}
}

func TestBlackHole_GathersArrows_Closes(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	sideline(t, room)
	// Out of reach, so that every tick has an update
	joinAt(t, room, "bystander", 700, groundY)
	// Over a low post
	right := placeLooseArrow(t, room, "right", openX+120, groundArrowY-150)
	left := placeLooseArrow(t, room, "left", openX-190, groundArrowY-40)
	// Behind the post, which stops it
	addPost(room, "post", openX+40, 520)
	behind := placeLooseArrow(t, room, "behind", openX+80, groundArrowY-5)
	outside := placeLooseArrow(t, room, "outside", openX-201, groundArrowY)
	mine := placeLooseArrow(t, room, "mine", openX+100, groundArrowY-80)
	mine.SetState(constants.StateKind, constants.ItemKindMine)
	room.addObject(game_objects.NewItemGameObject("item", constants.ItemKindBomb, openX-100, groundY))
	hole := landHole(t, room, clock)
	starts := map[*game_objects.ArrowGameObject][2]float64{}
	for _, arrow := range []*game_objects.ArrowGameObject{outside, mine} {
		starts[arrow] = arrowXY(arrow)
	}

	// Not an arrow in flight
	placeArrow(room, "flying", roomPlayer(t, room, "victim"), openX-100, openY+200, false)
	flying := storedArrow(t, room, "flying")
	flying.SetState(constants.StateDx, 400.0)
	flying.SetState(constants.StateDy, 0.0)
	tickUpdate(t, room, clock)
	if got := arrowXY(flying)[0]; got != openX-100+400*testTickInterval.Seconds() {
		t.Errorf("the arrow in flight is at x %v, want it on its way at %v", got, openX-100+400*testTickInterval.Seconds())
	}
	room.removeObject(flying)

	// 190 px at 300 px/s takes about 0.63 s
	quietPullTicks(t, room, clock, time.Second, nil)
	for _, arrow := range []*game_objects.ArrowGameObject{right, left} {
		if got := arrowXY(arrow); got != [2]float64{openX, bombLandY} {
			t.Errorf("arrow %s is at %v, want it at the hole", arrow.GetID(), got)
		}
	}
	if got := arrowXY(behind); got[0] < openX+60 || got[0] > openX+60+arrowSlideStep() {
		t.Errorf("the arrow behind the post is at %v, want it stopped at the post's side at x %v", got, openX+60)
	}
	for arrow, start := range starts {
		if got := arrowXY(arrow); got != start {
			t.Errorf("arrow %s moved from %v to %v, want it left alone", arrow.GetID(), start, got)
		}
	}
	if x, y := itemXY(t, onlyItem(t, room)); x != openX-100 || y != groundY {
		t.Errorf("the item is at (%v, %v), want it left alone", x, y)
	}

	// Open for 2 s from its landing tick, then its own arrow lies there
	quietPullTicks(t, room, clock, time.Second-2*testTickInterval, nil)
	assertOpenHole(t, hole.GetState())
	update := quietPullTicks(t, room, clock, testTickInterval, nil)
	assertClosedHole(t, update.ObjectStates["hole"], openX, bombLandY)
	if !inRoom(room, hole) {
		t.Fatal("the arrow of the black hole is gone")
	}

	// It pulls nothing any more
	joinAt(t, room, "late", besideHole(-150), groundY)
	placeLooseArrow(t, room, "late arrow", openX+150, groundArrowY)
	quietPullTicks(t, room, clock, 500*time.Millisecond, nil)
	if got := storedXY(t, room, "late"); got != [2]float64{besideHole(-150), groundY} {
		t.Errorf("a player is pulled to %v after the hole closed", got)
	}
	if got := arrowXY(storedArrow(t, room, "late arrow")); got != [2]float64{openX + 150, groundArrowY} {
		t.Errorf("an arrow is pulled to %v after the hole closed", got)
	}
}

func TestBlackHole_NoPickupWhileOpen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	victim := roomPlayer(t, room, "victim")
	victim.SetState(constants.StateArrowCount, 1)
	placePlayer(room, victim, openX, groundY)
	landHole(t, room, clock)

	quietPullTicks(t, room, clock, 2*time.Second-2*testTickInterval, nil)
	if got := storedArrowCount(t, victim); got != 1 {
		t.Fatalf("the player on the hole has %d arrows, want 1: it picked up the hole", got)
	}
	// It closes at the end of a tick, and the next one picks it up
	quietPullTicks(t, room, clock, 3*testTickInterval, nil)
	if got := storedArrowCount(t, victim); got != 2 {
		t.Errorf("the player on the closed hole has %d arrows, want 2", got)
	}
}

func TestBlackHoleArrow_HitsPlayer_OpensThere(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		arrows int
		shield bool
	}{
		"victim with arrows":    {arrows: 2},
		"victim without arrows": {arrows: 0},
		"shield absorbs it":     {arrows: 2, shield: true},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			victim := roomPlayer(t, room, "victim")
			victim.SetState(constants.StateArrowCount, tt.arrows)
			if tt.shield {
				giveShield(t, room, "victim")
			}
			placePlayer(room, victim, openX, openY)
			near := joinAt(t, room, "near", openX+150, openY-100)
			placeArrow(room, "hole", roomPlayer(t, room, "killer"), openX-35, openY, false)
			storedArrow(t, room, "hole").SetState(constants.StateKind, constants.ItemKindBlackHole)

			update := tickUpdate(t, room, clock)
			if deaths := deathsInUpdate(update); tt.shield != (len(deaths) == 0) {
				t.Fatalf("deaths %v, want the victim dead unless its shield saved it", deaths)
			}
			var left *game_objects.ArrowGameObject
			for _, arrow := range roomArrows(room) {
				if arrow.GetID() != "hole" {
					left = arrow
				}
			}
			if left == nil || arrowXY(left) != [2]float64{openX, openY} || arrowKind(left) != constants.ItemKindBlackHole {
				t.Fatalf("the arrow left is %v, want a black hole arrow at the victim's place", left)
			}
			assertOpenHole(t, tickUpdate(t, room, clock).ObjectStates[left.GetID()])

			nearStart := holeDistanceFrom(near, openX, openY)
			quietPullTicks(t, room, clock, 200*time.Millisecond, nil)
			if got := holeDistanceFrom(near, openX, openY); got >= nearStart {
				t.Errorf("the player near the hit went from %v px to %v px from it, want it pulled in", nearStart, got)
			}
			quietPullTicks(t, room, clock, 2*time.Second, nil)
			assertClosedHole(t, left.GetState(), openX, openY)
		})
	}
}

func TestBlackHoleArrow_FromItem_FiredAndCaught(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	killer, catcher := roomPlayer(t, room, "killer"), roomPlayer(t, room, "victim")
	placePlayer(room, killer, openX, openY)
	placePlayer(room, catcher, openX+60, openY)
	room.addObject(game_objects.NewItemGameObject("item", constants.ItemKindBlackHole, openX, openY))
	quietPullTicks(t, room, clock, testTickInterval, nil)
	assertHolds(t, room, "killer", constants.ItemKindBlackHole)

	arrow := shoot(t, room, "killer", openX+100, openY)
	if kind := arrowKind(arrow); kind != constants.ItemKindBlackHole {
		t.Fatalf("the arrow has kind %q, want a black hole arrow", kind)
	}
	assertHolds(t, room, "killer", "")
	click(room, "victim", 2, true, openX, openY)
	quietPullTicks(t, room, clock, 140*time.Millisecond, nil)
	assertHolds(t, room, "victim", constants.ItemKindBlackHole)
}

func TestBlackHole_ResetOrNewRound_Removed(t *testing.T) {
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
			landHole(t, room, clock)
			quietPullTicks(t, room, clock, 500*time.Millisecond, nil)

			restart(room)

			if flying, grounded := usableArrows(room); flying != 0 || grounded != 0 {
				t.Errorf("%d arrows flying and %d landed, want none", flying, grounded)
			}
			victim := roomPlayer(t, room, "victim")
			placePlayer(room, victim, besideHole(150), groundY)
			quietPullTicks(t, room, clock, 200*time.Millisecond, nil)
			if got := storedXY(t, room, "victim"); got != [2]float64{besideHole(150), groundY} {
				t.Errorf("a player is pulled to %v after the restart", got)
			}
		})
	}
}

func TestItemDrops_BlackHole_DropsWhereChosen(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBlackHole))
	runTicks(room, clock, 10*time.Second)
	x, y := itemXY(t, onlyItem(t, room))
	placePlayer(room, roomPlayer(t, room, "victim"), x, y)
	runTicks(room, clock, testTickInterval)
	assertHolds(t, room, "victim", constants.ItemKindBlackHole)
}

func TestBlackHole_TwoHoles_PullsAddUp(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil)
	sideline(t, room)
	// Halfway between two holes, which pull it both ways at once
	joinAt(t, room, "between", openX, groundY)
	// In reach of the left one only
	left := joinAt(t, room, "left", openX-250, groundY)
	openHoleAt(t, room, "left hole", openX-100, groundArrowY)
	openHoleAt(t, room, "right hole", openX+100, groundArrowY)

	quietPullTicks(t, room, clock, 300*time.Millisecond, nil)
	if got := storedXY(t, room, "between"); math.Abs(got[0]-openX) > 1e-6 {
		t.Errorf("the player between the holes went to x %v, want it held at %v by both", got[0], openX)
	}
	if x, _, _ := left.Location(); x <= openX-250 {
		t.Errorf("the player in reach of one hole stayed at x %v, want it pulled right", x)
	}
}

func TestBlackHole_PulledAcrossRoomEdge_WrapsUnlessBlocked(t *testing.T) {
	t.Parallel()
	for name, blocked := range map[string]bool{"wraps": false, "wrap blocked": true} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			sideline(t, room)
			// The room's right edge, where the wrap puts a player that crosses the left wrap line
			const wallLeft, wallRight = constants.RoomSizePixelsX, constants.RoomSizePixelsX + 80
			const wallTop, wallBottom = 200.0, 400.0
			if blocked {
				// Where the wrap would put the player
				room.addObject(game_objects.NewBlockGameObject("wall", []*geo.Point{
					geo.NewPoint(wallLeft, wallTop), geo.NewPoint(wallRight, wallTop), geo.NewPoint(wallRight, wallBottom), geo.NewPoint(wallLeft, wallBottom),
				}))
			}
			// Beyond the left edge, so the pull carries the player past the wrap line
			openHoleAt(t, room, "hole", -60, 300)
			player := joinAt(t, room, "player", 60, 300)
			wrapped := false
			quietPullTicks(t, room, clock, 500*time.Millisecond, func() {
				x, y, _ := player.Location()
				// The pull wraps the player itself, so that no tick leaves it beyond the line
				if x < -constants.RoomWrapDistancePx {
					t.Fatalf("the player at x %v ended a tick past the wrap line", x)
				}
				if blocked && x > wallLeft-constants.PlayerRadius && y > wallTop-constants.PlayerRadius && y < wallBottom+constants.PlayerRadius {
					t.Fatalf("the player at (%v, %v) is inside the wall", x, y)
				}
				wrapped = wrapped || x > constants.RoomSizePixelsX
			})
			x, _, _ := player.Location()
			if !blocked && (!wrapped || x <= constants.RoomSizePixelsX) {
				t.Errorf("the player is at x %v, want it wrapped to the right side and left there, out of reach", x)
			}
			if blocked && (wrapped || x < -constants.RoomWrapDistancePx) {
				t.Errorf("the player is at x %v (wrapped %v), want the wrap refused at the wrap line", x, wrapped)
			}
		})
	}
}
