package server

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

func TestMatch_Countdown_PrecedesEveryRound(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithRounds(2))
	m := &matchTest{t: t, room: room, clock: clock}
	m.room.RemovePlayer("victim")
	m.tick(time.Second)
	m.assertPhase(types.MatchPhaseWaiting, 0)

	// countsDown checks the countdown of a round that started in the last tick
	countsDown := func(round int) {
		t.Helper()
		m.assertPhase(types.MatchPhaseCountdown, round)
		m.assertPlaced("killer", "victim")
		if got, want := room.matchInfo().CountdownEndMs, clock.Now().UnixMilli()+1800; got != want {
			t.Errorf("the countdown ends at %d, want %d", got, want)
		}
		m.tick(1800*time.Millisecond - time.Nanosecond)
		m.assertPhase(types.MatchPhaseCountdown, round)
		m.tick(time.Nanosecond)
		m.assertPhase(types.MatchPhasePlaying, round)
		message, err := json.Marshal(fullUpdate(room))
		if err != nil || strings.Contains(string(message), "countdownEndMs") {
			t.Errorf("update %s (%v), want one without the end of a countdown", message, err)
		}
	}

	m.join("victim")
	m.tick(testTickInterval)
	countsDown(1)
	m.kill("killer", "victim")
	m.tick(roundOverTime)
	countsDown(2)
	m.kill("killer", "victim")
	m.tick(matchOverTime)
	countsDown(1)
}

func TestMatch_Countdown_JoinerWaitsForNextRound(t *testing.T) {
	t.Parallel()
	m := newCountdownTest(t, 2)
	m.join("third")
	m.assertDead("third", true)
	m.playRound(1)
	m.assertDead("third", true)
	m.kill("killer", "victim")
	m.assertWinner("killer")

	m.tick(roundOverTime)
	m.assertPlaced("killer", "victim", "third")
}

// countdownRoom returns a match room at the start of a countdown, where the players always
// spawn at the same places.
func countdownRoom(t *testing.T) *matchTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, WithRounds(2), WithSeed(1))
	m := &matchTest{t: t, room: room, clock: clock}
	m.tick(0)
	m.assertPhase(types.MatchPhaseCountdown, 1)
	return m
}

func TestMatch_Countdown_NobodyActs(t *testing.T) {
	t.Parallel()
	key := func(key string, isDown bool) func(room *GameRoom) *HandleEventResult {
		return func(room *GameRoom) *HandleEventResult { return sendKey(room, "killer", key, isDown) }
	}
	click := func(button int, isDown bool) func(room *GameRoom) *HandleEventResult {
		return func(room *GameRoom) *HandleEventResult {
			return applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerClickInput, map[string]interface{}{
				"playerId": "killer", "isDown": isDown, "button": button, "x": openX, "y": openY,
			}, 1, nil))
		}
	}
	for name, tt := range map[string]struct {
		down, up func(room *GameRoom) *HandleEventResult
		// walks says that the key, held, acts once the countdown is over
		walks bool
	}{
		"A":           {down: key("A", true), up: key("A", false), walks: true},
		"D":           {down: key("D", true), up: key("D", false), walks: true},
		"W":           {down: key("W", true), up: key("W", false)},
		"S":           {down: key("S", true), up: key("S", false)},
		"Space":       {down: key("SPACE", true), up: key("SPACE", false)},
		"left click":  {down: click(0, true), up: click(0, false)},
		"right click": {down: click(2, true), up: click(2, false)},
	} {
		for _, held := range []bool{false, true} {
			testName := name + " pressed"
			if held {
				testName = name + " held"
			}
			t.Run(testName, func(t *testing.T) {
				t.Parallel()
				// The same room without the input
				acting, still := countdownRoom(t), countdownRoom(t)
				send := func(input func(room *GameRoom) *HandleEventResult) {
					t.Helper()
					if result := input(acting.room); len(result.UpdatedObjects) != 0 || len(result.Events) != 0 {
						t.Errorf("the input changed %v and raised %v", result.UpdatedObjects, result.Events)
					}
				}
				tickBoth := func() {
					t.Helper()
					acting.tick(testTickInterval)
					still.tick(testTickInterval)
					// With the velocity, the arrows, and the catch window and cooldown
					got, want := roomPlayer(t, acting.room, "killer").GetState(), roomPlayer(t, still.room, "killer").GetState()
					if !reflect.DeepEqual(got, want) {
						t.Fatalf("state at %v:\n got %v\nwant %v", acting.clock.Now().UTC(), got, want)
					}
				}

				ticks := int(roundCountdown / testTickInterval)
				landed := false
				for i := range ticks - 1 {
					// In the air at first, and on the ground later
					if i%10 == 0 || held {
						send(tt.down)
						if !held {
							send(tt.up)
						}
					}
					tickBoth()
					if dy := roomPlayer(t, acting.room, "killer").GetState()[constants.StateDy]; i == 0 && dy == 0.0 {
						t.Error("the player in the air does not fall")
					} else if dy == 0.0 {
						landed = true
					}
				}
				if !landed {
					t.Error("the player did not land")
				}
				if held && tt.walks {
					return
				}

				acting.assertPhase(types.MatchPhaseCountdown, 1)
				tickBoth()
				acting.assertPhase(types.MatchPhasePlaying, 1)
				tickBoth()
				// The release after the start of a press from before it
				tt.up(acting.room)
				for range 10 {
					tickBoth()
				}
				if flying, _ := usableArrows(acting.room); flying != 0 {
					t.Errorf("%d arrows fly, want none", flying)
				}
			})
		}
	}

	t.Run("aims", func(t *testing.T) {
		t.Parallel()
		m := countdownRoom(t)
		applyEvent(m.room, game_objects.NewGameEvent(m.room.ID, game_objects.EventPlayerDirection, map[string]interface{}{
			"playerId": "killer", "direction": 0.5,
		}, 1, nil))
		update := tickUpdate(t, m.room, m.clock)
		if dir := update.ObjectStates["killer"][constants.StateDir]; dir != 0.5 {
			t.Errorf("dir = %v, want 0.5", dir)
		}
	})
}

func TestMatch_Countdown_HeldKeyWalksAtStart(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		input func(room *GameRoom)
		dx    float64
	}{
		"D held":                {input: func(room *GameRoom) { pressKey(room, "killer", "D") }, dx: walkPxPerSec},
		"a held, in lower case": {input: func(room *GameRoom) { pressKey(room, "killer", "a") }, dx: -walkPxPerSec},
		"D released":            {input: func(room *GameRoom) { pressKey(room, "killer", "D"); releaseKey(room, "killer", "D") }},
		"both, A pressed last":  {input: func(room *GameRoom) { pressKey(room, "killer", "D"); pressKey(room, "killer", "A") }, dx: -walkPxPerSec},
		"both, and A released": {input: func(room *GameRoom) {
			pressKey(room, "killer", "D")
			pressKey(room, "killer", "A")
			releaseKey(room, "killer", "A")
		}, dx: walkPxPerSec},
		"released by a rejoin":  {input: func(room *GameRoom) { pressKey(room, "killer", "D"); releaseAllKeys(room, "killer") }},
		"D of the other player": {input: func(room *GameRoom) { pressKey(room, "victim", "D") }},
		"D held, with W and S": {input: func(room *GameRoom) {
			pressKey(room, "killer", "D")
			pressKey(room, "killer", "W")
			pressKey(room, "killer", "S")
		}, dx: walkPxPerSec},
		"nothing held, and a click": {input: func(room *GameRoom) { applyEvent(room, leftClick(room.ID, "killer", true)) }},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			m := countdownRoom(t)
			killer := roomPlayer(t, m.room, "killer")
			placePlayer(m.room, killer, openX, groundY)
			m.tick(testTickInterval)
			tt.input(m.room)
			runTicks(m.room, m.clock, roundCountdown-2*testTickInterval)
			m.assertPhase(types.MatchPhaseCountdown, 1)

			update := tickUpdate(t, m.room, m.clock)
			m.assertPhase(types.MatchPhasePlaying, 1)
			if state := update.ObjectStates["killer"]; state[constants.StateDx] != tt.dx || state[constants.StateX] != openX {
				t.Errorf("at the start the player is at x %v with dx %v, want %v and %v", state[constants.StateX], state[constants.StateDx], openX, tt.dx)
			}
			m.tick(testTickInterval)
			x, _ := playerXY(t, killer)
			if want := openX + tt.dx*testTickInterval.Seconds(); math.Abs(x-want) > 1e-6 {
				t.Errorf("after the first tick the player is at x %v, want %v", x, want)
			}
		})
	}
}

// releaseAllKeys releases the keys of a player, as a rejoin does.
func releaseAllKeys(room *GameRoom, id string) {
	applyEvent(room, game_objects.NewGameEvent(room.ID, game_objects.EventPlayerKeysReleased, map[string]interface{}{"playerId": id}, 1, nil))
}

func TestMatch_Countdown_StartsNoClock(t *testing.T) {
	t.Parallel()
	room, clock := newManualClockRoom(t, nil, WithRounds(3), WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(time.Second))
	m := &matchTest{t: t, room: room, clock: clock}
	m.tick(0)
	for round := 1; round <= 2; round++ {
		m.assertPhase(types.MatchPhaseCountdown, round)
		// None until 1 s after the countdown
		expectNextItem(t, room, clock, roundCountdown+time.Second)
		m.assertPhase(types.MatchPhasePlaying, round)

		runTicks(room, clock, roundTimeLimit-time.Second-testTickInterval)
		m.assertPhase(types.MatchPhasePlaying, round)
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhaseRoundOver, round)
		m.assertWinner("")
		m.tick(roundOverTime)
	}
}
