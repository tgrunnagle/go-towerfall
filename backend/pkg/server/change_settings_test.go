package server

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"

	"github.com/gorilla/websocket"
)

// roomSettings returns a copy of the room's settings.
func roomSettings(room *GameRoom) *types.RoomSettings {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	return cloneSettings(room.settings)
}

// changeAs asks, as the player with the ID given, for the room's settings as edit leaves them,
// which must be valid, as the handler does after its checks.
func changeAs(t *testing.T, room *GameRoom, playerID string, edit func(*types.RoomSettings)) (bool, error) {
	t.Helper()
	settings := roomSettings(room)
	edit(settings)
	if err := room.validateSettings(settings); err != nil {
		t.Fatalf("the settings %+v are invalid: %v", settings, err)
	}
	return room.changeSettings(playerID, normalizeSettings(settings))
}

// mustChange is changeAs for a change that the room accepts.
func mustChange(t *testing.T, room *GameRoom, playerID string, edit func(*types.RoomSettings)) {
	t.Helper()
	if changed, err := changeAs(t, room, playerID, edit); err != nil || !changed {
		t.Fatalf("the change was accepted = %v with error %v, want it accepted", changed, err)
	}
}

// featureTurnedOff returns an edit of settings that turns an optional feature off.
func featureTurnedOff(name string) func(*types.RoomSettings) {
	return func(settings *types.RoomSettings) {
		settings.DisabledFeatures = append(settings.DisabledFeatures, name)
	}
}

// matchInPhase returns a match room whose game master is "killer", in phase, where the killer
// has won every round so far. A match that is over or paused was of one round, every other of
// 3. The room reads a wall clock that stands still, unless opts give it another.
func matchInPhase(t *testing.T, phase types.MatchPhase, opts ...RoomOption) *matchTest {
	t.Helper()
	roundsToWin := 3
	if phase == types.MatchPhaseMatchOver || phase == types.MatchPhasePaused {
		roundsToWin = 1
	}
	opts = append([]RoomOption{WithRounds(roundsToWin), withWallClock(newWallClock().Now)}, opts...)
	room, clock := newManualClockRoom(t, nil, opts...)
	room.setGameMaster("killer")
	m := &matchTest{t: t, room: room, clock: clock}
	if phase == types.MatchPhaseWaiting {
		return m
	}
	m.tick(0)
	if phase == types.MatchPhaseCountdown {
		return m
	}
	m.playRound(1)
	if phase == types.MatchPhasePlaying {
		return m
	}
	m.kill("killer", "victim")
	if phase == types.MatchPhaseRoundOver {
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		return m
	}
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	if phase == types.MatchPhasePaused {
		if err := room.pauseMatch("killer"); err != nil {
			t.Fatalf("pausing at the end of the match: %v", err)
		}
		m.assertPhase(types.MatchPhasePaused, 1)
	}
	return m
}

func TestChangeSettings_FreePlay(t *testing.T) {
	t.Parallel()

	t.Run("jump pads turned off stop the next tick's throw", func(t *testing.T) {
		t.Parallel()
		walkToPad := func() (*GameRoom, *game_objects.PlayerGameObject, func() *types.GameUpdate) {
			room, clock, player := tileRoom(t, 300, groundY)
			room.setGameMaster("killer")
			addPad(room, "pad", 340, groundY)
			pressKey(room, "player", "D")
			return room, player, func() *types.GameUpdate { return tickUpdate(t, room, clock) }
		}
		// With jump pads on, the tick in which the player reaches the pad throws it
		_, _, tick := walkToPad()
		throwTick := 0
		for i := 1; i <= 40 && throwTick == 0; i++ {
			if len(eventsOf(tick(), game_objects.EventJumpPadUsed)) > 0 {
				throwTick = i
			}
		}
		if throwTick == 0 {
			t.Fatal("the pad threw nobody in 40 ticks with jump pads on")
		}

		room, player, tick := walkToPad()
		for range throwTick - 1 {
			tick()
		}
		mustChange(t, room, "killer", featureTurnedOff(FeatureJumpPads))
		for range 40 {
			if len(eventsOf(tick(), game_objects.EventJumpPadUsed)) > 0 || stateNumber(t, player, constants.StateDy) == padThrowDy {
				t.Fatal("the pad threw the player after jump pads were turned off")
			}
		}
	})

	t.Run("items turned on drop one an interval after the change", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		room.setGameMaster("killer")
		runTicks(room, clock, time.Second)
		if items := roomItems(room); len(items) != 0 {
			t.Fatalf("%d items in a room created without items", len(items))
		}
		mustChange(t, room, "killer", func(settings *types.RoomSettings) {
			settings.ItemDrops = true
			settings.ItemKinds = []string{constants.ItemKindBomb}
			intervalSec := 5
			settings.ItemDropIntervalSec = &intervalSec
		})
		expectNextItem(t, room, clock, 5*time.Second)
		if kind := onlyItem(t, room).Kind(); kind != constants.ItemKindBomb {
			t.Errorf("the item is a %q, want a bomb, the one kind of the change", kind)
		}
	})

	t.Run("crumbling platforms turned off let a platform set off go and come back, and set none off", func(t *testing.T) {
		t.Parallel()
		room, clock, player, crumble := crumbleRoom(t)
		room.setGameMaster("killer")
		tickUpdate(t, room, clock)
		goesAt := clock.Now().Add(crumbleGoDelay)
		if _, goesMs := crumbleState(t, crumble); goesMs != goesAt.UnixMilli() {
			t.Fatalf("goesMs = %d after the first tick on it, want %d", goesMs, goesAt.UnixMilli())
		}

		mustChange(t, room, "killer", featureTurnedOff(FeatureCrumblingPlatforms))
		tickUntil(t, room, clock, goesAt, nil)
		if gone, _ := crumbleState(t, crumble); !gone || isSolid(crumble) {
			t.Fatal("the platform that was set off did not go")
		}
		tickUntil(t, room, clock, goesAt.Add(crumbleBackDelay+testTickInterval), nil)
		if gone, goesMs := crumbleState(t, crumble); gone || goesMs != 0 || !isSolid(crumble) {
			t.Fatalf("the platform has gone = %v and goesMs = %d after it went, want it back", gone, goesMs)
		}

		placePlayer(room, player, crumbleMidX, onCrumbleY)
		tickUntil(t, room, clock, clock.Now().Add(crumbleGoDelay+2*testTickInterval), nil)
		if gone, goesMs := crumbleState(t, crumble); gone || goesMs != 0 {
			t.Errorf("the platform has gone = %v and goesMs = %d with a player on it, want it solid and not set off", gone, goesMs)
		}
	})
}

// pendingOf returns a copy of the settings of the room that wait for the next round, or nil.
func pendingOf(room *GameRoom) *types.RoomSettings {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	return cloneSettings(room.pendingSettings)
}

// edited returns a copy of settings as edit leaves them, normalized as the handler leaves them.
func edited(settings *types.RoomSettings, edit func(*types.RoomSettings)) *types.RoomSettings {
	settings = cloneSettings(settings)
	edit(settings)
	return normalizeSettings(settings)
}

// toNextRound plays on from phase, in which the match of matchInPhase is, to the countdown of the
// next round: the killer wins the round that is on, and the wait after it ends.
func (m *matchTest) toNextRound(phase types.MatchPhase) {
	m.t.Helper()
	switch phase {
	case types.MatchPhaseCountdown:
		m.playRound(1)
		m.kill("killer", "victim")
	case types.MatchPhasePlaying:
		m.kill("killer", "victim")
	}
	m.endRoundWait()
	// The match that is over was of one round, and the next one starts at round 1
	next := 2
	if phase == types.MatchPhaseMatchOver {
		next = 1
	}
	m.assertPhase(types.MatchPhaseCountdown, next)
}

// A change made during countdown, playing, round_over or match_over changes nothing until the next
// round, but the name: the settings in effect stay, and every check reads them, the lava's, the
// hazards', the items' and the awards'. At the next round the change is in effect, and nothing
// waits any more.
func TestChangeSettings_Pending(t *testing.T) {
	t.Parallel()
	changes := []struct {
		name string
		edit func(*types.RoomSettings)
		// unchanged checks, during the round of the change, that the room plays as before it
		unchanged func(m *matchTest)
		// inEffect checks, from the next round on, that the room plays by the change
		inEffect func(m *matchTest)
	}{
		{
			name: "spikes off",
			edit: featureTurnedOff(FeatureSpikes),
			unchanged: func(m *matchTest) {
				if m.room.featureOff(FeatureSpikes) {
					m.t.Error("spikes are off before the next round")
				}
			},
			inEffect: func(m *matchTest) {
				if !m.room.featureOff(FeatureSpikes) {
					m.t.Error("spikes are on in the next round")
				}
			},
		},
		{
			name: "awards off",
			edit: featureTurnedOff(FeatureAwards),
			unchanged: func(m *matchTest) {
				if m.room.featureOff(FeatureAwards) {
					m.t.Error("awards are off before the next round")
				}
			},
			inEffect: func(m *matchTest) {
				if !m.room.featureOff(FeatureAwards) {
					m.t.Error("awards are on in the next round")
				}
			},
		},
		{
			name: "sudden death on",
			edit: func(settings *types.RoomSettings) { settings.SuddenDeath = true },
			unchanged: func(m *matchTest) {
				if m.room.match.suddenDeath {
					m.t.Error("the match has sudden death before the next round")
				}
				m.room.simLock.Lock()
				_, rises := m.room.lavaRoseAt()
				m.room.simLock.Unlock()
				if rises {
					m.t.Error("lava rises before the next round")
				}
			},
			inEffect: func(m *matchTest) {
				runTicks(m.room, m.clock, roundCountdown)
				m.room.simLock.Lock()
				_, rises := m.room.lavaRoseAt()
				m.room.simLock.Unlock()
				if !m.room.match.suddenDeath || !rises {
					m.t.Errorf("sudden death %v and lava rising %v in the next round, want both", m.room.match.suddenDeath, rises)
				}
			},
		},
		{
			name: "items on",
			edit: itemsTo(1, constants.ItemKindBomb),
			unchanged: func(m *matchTest) {
				m.room.simLock.Lock()
				on := m.room.itemDropsOn()
				m.room.simLock.Unlock()
				if on {
					m.t.Error("items drop before the next round")
				}
			},
			inEffect: func(m *matchTest) {
				runTicks(m.room, m.clock, roundCountdown+1500*time.Millisecond)
				if items := roomItems(m.room); len(items) != 1 {
					m.t.Errorf("%d items in the next round 1 s after its countdown, want 1", len(items))
				}
			},
		},
	}
	for _, phase := range []types.MatchPhase{types.MatchPhaseCountdown, types.MatchPhasePlaying, types.MatchPhaseRoundOver, types.MatchPhaseMatchOver} {
		for _, change := range changes {
			t.Run(string(phase)+" "+change.name, func(t *testing.T) {
				t.Parallel()
				m := matchInPhase(t, phase)
				before := roomSettings(m.room)
				want := edited(before, change.edit)
				mustChange(t, m.room, "killer", change.edit)
				if got := roomSettings(m.room); !reflect.DeepEqual(got, before) {
					t.Errorf("the settings in effect are %+v after the change, want %+v until the next round", got, before)
				}
				if got := pendingOf(m.room); !reflect.DeepEqual(got, want) {
					t.Errorf("the settings that wait are %+v, want %+v", got, want)
				}
				wantSent := cloneSettings(want)
				wantSent.RoomName = m.room.RoomName()
				if got := fullUpdate(m.room).PendingSettings; !reflect.DeepEqual(got, wantSent) {
					t.Errorf("a full update has pendingSettings %+v, want %+v", got, wantSent)
				}
				change.unchanged(m)
				m.assertPhase(phase, 1)

				m.toNextRound(phase)
				if got := roomSettings(m.room); !reflect.DeepEqual(got, want) {
					t.Errorf("the settings in effect are %+v in the next round, want %+v", got, want)
				}
				if got := pendingOf(m.room); got != nil {
					t.Errorf("the settings %+v still wait in the next round", got)
				}
				if got := fullUpdate(m.room).PendingSettings; got != nil {
					t.Errorf("a full update in the next round has pendingSettings %+v, want none", got)
				}
				change.inEffect(m)
			})
		}
	}

	t.Run("a second change replaces the first, and the settings in effect cancel it", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		before := roomSettings(m.room)
		mustChange(t, m.room, "killer", featureTurnedOff(FeatureSpikes))
		suddenDeath := func(settings *types.RoomSettings) { settings.SuddenDeath = true }
		mustChange(t, m.room, "killer", suddenDeath)
		if got, want := pendingOf(m.room), edited(before, suddenDeath); !reflect.DeepEqual(got, want) {
			t.Errorf("the settings that wait are %+v after a second change, want %+v", got, want)
		}
		if changed, err := changeAs(t, m.room, "killer", suddenDeath); changed || err != nil {
			t.Errorf("the change that waits sent again: changed = %v, error %v, want neither", changed, err)
		}

		// The settings in effect, sent back, cancel what waits
		if changed, err := m.room.changeSettings("killer", cloneSettings(before)); !changed || err != nil {
			t.Fatalf("the settings in effect sent back: changed = %v, error %v, want a change", changed, err)
		}
		if got := pendingOf(m.room); got != nil {
			t.Errorf("the settings %+v wait after the settings in effect were sent back", got)
		}
		if changed, err := m.room.changeSettings("killer", cloneSettings(before)); changed || err != nil {
			t.Errorf("the settings in effect sent back again: changed = %v, error %v, want neither", changed, err)
		}
		m.toNextRound(types.MatchPhasePlaying)
		if got := roomSettings(m.room); !reflect.DeepEqual(got, before) {
			t.Errorf("the settings are %+v in the next round after a cancel, want %+v", got, before)
		}
	})

	t.Run("a change in round_over is in effect in every step of the next round's start", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(MaxItemDropIntervalSec*time.Second))
		first := m.room.currentMap()
		m.tick(0)
		players := []string{"killer", "victim"}
		m.winRound(1, "killer", players)
		m.endRoundWait()
		if got := m.room.currentMap(); got != first {
			t.Fatalf("round 2 is on %q without map rotation, want %q", got.GetName(), first.GetName())
		}
		m.winRound(2, "killer", players)
		m.assertPhase(types.MatchPhaseRoundOver, 2)

		// The victim is 2 behind, so round 3 would give it a comeback shield
		mustChange(t, m.room, "killer", func(settings *types.RoomSettings) {
			settings.MapRotation = true
			featureTurnedOff(FeatureComebackShields)(settings)
		})
		m.endRoundWait()
		m.assertPhase(types.MatchPhaseCountdown, 3)
		if got := m.room.currentMap(); got == first {
			t.Errorf("round 3 is on %q after map rotation was turned on, want another map", got.GetName())
		}
		for _, id := range players {
			effects := roomPlayer(t, m.room, id).GetState()[constants.StateEffects].(map[string]float64)
			if _, shielded := effects[constants.ItemKindShield]; shielded {
				t.Errorf("%s starts round 3 with a shield after comeback shields were turned off", id)
			}
		}
	})

	t.Run("awards turned off in the last round of a match are given at its end, and none in the next match", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 1)
		m.room.setGameMaster("killer")
		dash(m.room, "killer")
		mustChange(t, m.room, "killer", featureTurnedOff(FeatureAwards))
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.assertAwards(award(types.AwardDashes, "killer", 1))
		m.endRoundWait()
		m.playRound(1)
		dash(m.room, "killer")
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseMatchOver, 1)
		m.assertAwards()
	})

	t.Run("the round that comes into effect sends a full update without pendingSettings", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseRoundOver)
		mustChange(t, m.room, "killer", featureTurnedOff(FeatureSpikes))
		m.clock.Advance(roundOverTime)
		update := eventUpdate(m.room, roomTick(m.room))
		if update == nil || !update.FullUpdate || update.PendingSettings != nil || !slices.Contains(update.Settings.DisabledFeatures, FeatureSpikes) {
			t.Errorf("the update of the next round is %+v, want a full one with spikes off and no pendingSettings", update)
		}
	})
}

// A change in free play, and in a match room in waiting or paused, is in effect at once, and drops
// a change that waits. A pause keeps a change made in match_over, and the resume puts it in effect.
func TestChangeSettings_Immediate(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name string
		room func(t *testing.T) *GameRoom
	}{
		{"free play", func(t *testing.T) *GameRoom {
			room, _ := newManualClockRoom(t, nil)
			room.setGameMaster("killer")
			return room
		}},
		{string(types.MatchPhaseWaiting), func(t *testing.T) *GameRoom { return matchInPhase(t, types.MatchPhaseWaiting).room }},
		{string(types.MatchPhasePaused), func(t *testing.T) *GameRoom { return matchInPhase(t, types.MatchPhasePaused).room }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room := tt.room(t)
			want := edited(roomSettings(room), featureTurnedOff(FeatureSpikes))
			mustChange(t, room, "killer", featureTurnedOff(FeatureSpikes))
			if got := roomSettings(room); !reflect.DeepEqual(got, want) {
				t.Errorf("the settings are %+v after the change, want %+v at once", got, want)
			}
			if !room.featureOff(FeatureSpikes) {
				t.Error("spikes are on after the change")
			}
			if got := pendingOf(room); got != nil {
				t.Errorf("the settings %+v wait, want none", got)
			}
			if got := fullUpdate(room).PendingSettings; got != nil {
				t.Errorf("a full update has pendingSettings %+v, want none", got)
			}
		})
	}

	t.Run("a pause keeps a change made in match_over, and the resume applies it", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseMatchOver)
		want := edited(roomSettings(m.room), featureTurnedOff(FeatureSpikes))
		mustChange(t, m.room, "killer", featureTurnedOff(FeatureSpikes))
		if err := m.room.pauseMatch("killer"); err != nil {
			t.Fatalf("pause: %v", err)
		}
		if got := pendingOf(m.room); !reflect.DeepEqual(got, want) {
			t.Fatalf("the settings that wait during the pause are %+v, want %+v", got, want)
		}
		if err := m.room.resumeMatch("killer"); err != nil {
			t.Fatalf("resume: %v", err)
		}
		m.assertPhase(types.MatchPhaseCountdown, 1)
		if got := roomSettings(m.room); !reflect.DeepEqual(got, want) || pendingOf(m.room) != nil {
			t.Errorf("after the resume the settings are %+v with %+v waiting, want %+v and none waiting", got, pendingOf(m.room), want)
		}
	})

	t.Run("a change during the pause is in effect at once and drops the one that waits", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseMatchOver)
		mustChange(t, m.room, "killer", featureTurnedOff(FeatureSpikes))
		if err := m.room.pauseMatch("killer"); err != nil {
			t.Fatalf("pause: %v", err)
		}
		suddenDeath := func(settings *types.RoomSettings) { settings.SuddenDeath = true }
		want := edited(roomSettings(m.room), suddenDeath)
		mustChange(t, m.room, "killer", suddenDeath)
		if got := roomSettings(m.room); !reflect.DeepEqual(got, want) || pendingOf(m.room) != nil {
			t.Errorf("the settings are %+v with %+v waiting, want %+v and none waiting", got, pendingOf(m.room), want)
		}
	})
}

// renamed returns an edit of settings that renames the room to name.
func renamed(name string) func(*types.RoomSettings) {
	return func(settings *types.RoomSettings) { settings.RoomName = name }
}

// A rename alone is accepted in every phase, a round included, and a rename with another change
// keeps the rules of that change.
func TestChangeSettings_Rename(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		phase types.MatchPhase
		// duringRound is whether a change other than the name waits for the next round
		duringRound bool
	}{
		{phase: types.MatchPhaseWaiting},
		{phase: types.MatchPhaseCountdown, duringRound: true},
		{phase: types.MatchPhasePlaying, duringRound: true},
		{phase: types.MatchPhaseRoundOver, duringRound: true},
		{phase: types.MatchPhaseMatchOver, duringRound: true},
		{phase: types.MatchPhasePaused},
	} {
		t.Run(string(tt.phase), func(t *testing.T) {
			t.Parallel()
			m := matchInPhase(t, tt.phase)
			before := roomSettings(m.room)

			mustChange(t, m.room, "killer", renamed("New name"))
			if got := m.room.RoomName(); got != "New name" {
				t.Errorf("the room is named %q after a rename, want %q", got, "New name")
			}
			if got := roomSettings(m.room); !reflect.DeepEqual(got, before) {
				t.Errorf("a rename left the settings %+v, want %+v", got, before)
			}

			changed, err := changeAs(t, m.room, "killer", func(settings *types.RoomSettings) {
				renamed("Other name")(settings)
				featureTurnedOff(FeatureSpikes)(settings)
			})
			if !changed || err != nil {
				t.Errorf("a rename with spikes off: changed = %v, error %v, want it accepted", changed, err)
			}
			// The name changes at once, also when the rest waits for the next round
			if got := m.room.RoomName(); got != "Other name" {
				t.Errorf("the room is named %q, want %q", got, "Other name")
			}
			if got := m.room.featureOff(FeatureSpikes); got == tt.duringRound {
				t.Errorf("spikes off = %v after the change, want %v", got, !tt.duringRound)
			}
		})
	}

	t.Run("the same name, or none, changes nothing", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		name := m.room.RoomName()
		for _, edit := range []func(*types.RoomSettings){renamed(name), renamed("")} {
			if changed, err := changeAs(t, m.room, "killer", edit); changed || err != nil {
				t.Errorf("changed = %v, error %v, want nothing changed", changed, err)
			}
		}
		if got := m.room.RoomName(); got != name {
			t.Errorf("the room is named %q, want %q", got, name)
		}
	})

	t.Run("only the game master renames", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting)
		name := m.room.RoomName()
		if changed, err := changeAs(t, m.room, "victim", renamed("New name")); changed || !errors.Is(err, errNotGameMaster) {
			t.Errorf("changed = %v, error %v, want %v", changed, err, errNotGameMaster)
		}
		if got := m.room.RoomName(); got != name {
			t.Errorf("the room is named %q, want %q", got, name)
		}
	})

	t.Run("a full update carries the new name", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		mustChange(t, m.room, "killer", renamed("New name"))
		if got := fullUpdate(m.room).Settings; got == nil || got.RoomName != "New name" {
			t.Errorf("the full update has the settings %+v, want roomName %q", got, "New name")
		}
	})
}

// A room name is required, not only spaces, and has at most 64 characters, on a change of settings
// and on a create.
// A refused one changes or creates nothing.
func TestRoomName_Validation(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	longest := strings.Repeat("é", MaxRoomNameLength)
	tooLong := strings.Repeat("a", MaxRoomNameLength+1)

	for _, tt := range []struct {
		name     string
		roomName *string
		status   int
		err      string
		// want is the room's name after the request
		want string
	}{
		{"empty", new(""), 400, "RoomName is required", "room"},
		{"only spaces", new("   "), 400, "RoomName is required", "room"},
		{"65 characters", &tooLong, 400, "RoomName must have at most 64 characters", "room"},
		{"64 characters", &longest, 200, "", longest},
		{"left out", nil, 200, "", longest},
	} {
		t.Run("settings, "+tt.name, func(t *testing.T) {
			body := map[string]any{"mapRotation": false, "suddenDeath": false, "itemDrops": false}
			if tt.roomName != nil {
				body["roomName"] = *tt.roomName
			}
			encoded, err := json.Marshal(body)
			if err != nil {
				t.Fatal(err)
			}
			status, message := st.doRaw(http.MethodPut, "/api/rooms/"+room.ID+"/settings", created.PlayerToken, encoded)
			if status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			if got := room.RoomName(); got != tt.want {
				t.Errorf("the room is named %q, want %q", got, tt.want)
			}
		})
	}

	for _, tt := range []struct {
		name     string
		roomName string
		status   int
		err      string
	}{
		{"empty", "", 400, "PlayerName and RoomName are required"},
		{"only spaces", "   ", 400, "RoomName is required"},
		{"65 characters", tooLong, 400, "RoomName must have at most 64 characters"},
		{"64 characters", longest, 200, ""},
	} {
		t.Run("create, "+tt.name, func(t *testing.T) {
			rooms := len(st.server.roomManager.GetGameRoomIDs())
			req := freePlayRequest
			req.RoomName = tt.roomName
			rr := doJSON(t, st.server.HandleCreateGame, http.MethodPost, "/api/createGame", req, nil)
			var response CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			if rr.Code != tt.status || response.Error != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", rr.Code, response.Error, tt.status, tt.err)
			}
			wantRooms := rooms
			if tt.status == http.StatusOK {
				wantRooms++
				defer st.server.roomManager.RemoveGameRoom(response.RoomID)
				if response.RoomName != tt.roomName {
					t.Errorf("the response names the room %q, want %q", response.RoomName, tt.roomName)
				}
			}
			if got := len(st.server.roomManager.GetGameRoomIDs()); got != wantRooms {
				t.Errorf("%d rooms, want %d", got, wantRooms)
			}
		})
	}
}

// itemsTo returns an edit of settings that makes items of the kinds given drop every intervalSec
// seconds.
func itemsTo(intervalSec int, kinds ...string) func(*types.RoomSettings) {
	return func(settings *types.RoomSettings) {
		settings.ItemDrops = true
		settings.ItemKinds = kinds
		settings.ItemDropIntervalSec = &intervalSec
	}
}

// itemsOff is an edit of settings that turns items off.
func itemsOff(settings *types.RoomSettings) {
	settings.ItemDrops = false
	settings.ItemKinds = nil
	settings.ItemDropIntervalSec = nil
}

// takeItem lets "killer" take the one item that lies in the room, in one tick.
func takeItem(t *testing.T, room *GameRoom, clock *simclock.ManualClock) *game_objects.ItemGameObject {
	t.Helper()
	item := onlyItem(t, room)
	x, y := itemXY(t, item)
	placePlayer(room, roomPlayer(t, room, "killer"), x, y)
	runTicks(room, clock, testTickInterval)
	if items := roomItems(room); len(items) != 0 {
		t.Fatal("the item was not taken")
	}
	return item
}

func TestChangeSettings_ItemDrops(t *testing.T) {
	t.Parallel()

	t.Run("new kinds and interval leave the running wait, and the next item is of a new kind", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(10*time.Second))
		room.setGameMaster("killer")
		runTicks(room, clock, 4*time.Second)
		mustChange(t, room, "killer", itemsTo(3, constants.ItemKindShield))
		// Due 10 s after the start, not 3 s after the change
		expectNextItem(t, room, clock, 6*time.Second)
		if kind := onlyItem(t, room).Kind(); kind != constants.ItemKindShield {
			t.Errorf("the item is a %q, want a shield, the one kind of the change", kind)
		}
	})

	t.Run("an item lies, items off and on again: no second item until it is taken", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(time.Second))
		room.setGameMaster("killer")
		expectNextItem(t, room, clock, time.Second)
		lying := onlyItem(t, room)
		mustChange(t, room, "killer", itemsOff)
		mustChange(t, room, "killer", itemsTo(1, constants.ItemKindBomb))
		runTicks(room, clock, 3*time.Second)
		if got := onlyItem(t, room); got != lying {
			t.Fatal("another item is in the room in place of the one that lay there")
		}
		takeItem(t, room, clock)
		expectNextItem(t, room, clock, time.Second)
	})

	t.Run("items off with an item lying: it goes once taken, and no new one drops", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb), WithItemDropInterval(time.Second))
		room.setGameMaster("killer")
		expectNextItem(t, room, clock, time.Second)
		mustChange(t, room, "killer", itemsOff)
		runTicks(room, clock, 2*time.Second)
		onlyItem(t, room)
		takeItem(t, room, clock)
		room.simLock.Lock()
		cleared := room.itemDrops.item == nil
		room.simLock.Unlock()
		if !cleared {
			t.Error("the room still holds the item that was taken")
		}
		runTicks(room, clock, 5*time.Second)
		if items := roomItems(room); len(items) != 0 {
			t.Errorf("%d items dropped with items off", len(items))
		}
	})

	t.Run("items turned on during a pause drop none while it lasts", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePaused)
		mustChange(t, m.room, "killer", itemsTo(1, constants.ItemKindBomb))
		runTicks(m.room, m.clock, 5*time.Second)
		m.assertPhase(types.MatchPhasePaused, 1)
		if items := roomItems(m.room); len(items) != 0 {
			t.Errorf("%d items dropped during the pause", len(items))
		}
	})
}

func TestChangeSettings_Guards(t *testing.T) {
	t.Parallel()

	t.Run("settings sent back unchanged while a round is played change nothing", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		if changed, err := changeAs(t, m.room, "killer", func(*types.RoomSettings) {}); changed || err != nil {
			t.Errorf("changed = %v with error %v, want neither", changed, err)
		}
	})

	t.Run("only the game master changes, pauses and resumes", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseMatchOver)
		if _, err := changeAs(t, m.room, "victim", featureTurnedOff(FeatureSpikes)); !errors.Is(err, errNotGameMaster) {
			t.Errorf("change by another player: error %v, want %v", err, errNotGameMaster)
		}
		if err := m.room.pauseMatch("victim"); !errors.Is(err, errNotGameMaster) {
			t.Errorf("pause by another player: error %v, want %v", err, errNotGameMaster)
		}
		if err := m.room.pauseMatch("killer"); err != nil {
			t.Fatalf("pause: %v", err)
		}
		if err := m.room.resumeMatch("victim"); !errors.Is(err, errNotGameMaster) {
			t.Errorf("resume by another player: error %v, want %v", err, errNotGameMaster)
		}
		m.assertPhase(types.MatchPhasePaused, 1)
	})

	t.Run("a training room has no settings", func(t *testing.T) {
		t.Parallel()
		room, _ := newManualClockRoom(t, &TrainingOptions{Enabled: true})
		room.setGameMaster("killer")
		if _, err := room.changeSettings("killer", &types.RoomSettings{}); !errors.Is(err, errNoSettings) {
			t.Errorf("error %v, want %v", err, errNoSettings)
		}
	})

	t.Run("a room created with a seed cannot turn items on", func(t *testing.T) {
		t.Parallel()
		room, _ := newManualClockRoom(t, nil, WithSeed(1))
		settings := roomSettings(room)
		itemsTo(5)(settings)
		const want = "itemDrops cannot be combined with trainingMode or seed"
		if err := room.validateSettings(settings); err == nil || err.Error() != want {
			t.Errorf("error %v, want %q", err, want)
		}
	})
}

func TestHandleChangeSettings_Requests(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	seed := int64(1)
	created, room := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "seeded", MapType: "default", Seed: &seed})
	trainingCreated, trainingRoom := st.create(CreateGameHTTPRequest{PlayerName: "trainer", RoomName: "training", MapType: "default", TrainingMode: true})
	st.take()
	itemsOn := roomSettings(room)
	itemsTo(5)(itemsOn)
	body, err := json.Marshal(itemsOn)
	if err != nil {
		t.Fatal(err)
	}
	path := func(room *GameRoom, action string) string { return "/api/rooms/" + room.ID + "/" + action }

	for _, tt := range []struct {
		name   string
		method string
		path   string
		token  string
		body   []byte
		status int
		err    string
	}{
		{"items on in a room created with a seed", http.MethodPut, path(room, "settings"), created.PlayerToken, body, 400, "itemDrops cannot be combined with trainingMode or seed"},
		{"settings with another method", http.MethodPost, path(room, "settings"), created.PlayerToken, body, 405, "Method not allowed"},
		{"pause with another method", http.MethodGet, path(room, "pause"), created.PlayerToken, nil, 405, "Method not allowed"},
		{"a room ID with a slash", http.MethodPut, "/api/rooms/a/b/settings", created.PlayerToken, body, 400, "Invalid URL format. Expected: /api/rooms/{roomId}/settings"},
		{"pause in a training room", http.MethodPost, path(trainingRoom, "pause"), trainingCreated.PlayerToken, nil, 409, string(errTrainingNoMatch)},
		{"resume in a training room", http.MethodPost, path(trainingRoom, "resume"), trainingCreated.PlayerToken, nil, 409, string(errTrainingNoMatch)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			status, message := st.doRaw(tt.method, tt.path, tt.token, tt.body)
			if status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			st.assertEvents(t)
		})
	}

	t.Run("a preflight", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodOptions, path(room, "settings"), nil)
		rr := httptest.NewRecorder()
		st.http.Config.Handler.ServeHTTP(rr, req)
		if rr.Code != http.StatusOK || rr.Header().Get("Access-Control-Allow-Methods") != "PUT, OPTIONS" {
			t.Errorf("status %d with Access-Control-Allow-Methods %q, want 200 and PUT, OPTIONS", rr.Code, rr.Header().Get("Access-Control-Allow-Methods"))
		}
	})
	if got := roomSettings(room); got.ItemDrops {
		t.Errorf("the seeded room has the settings %+v, want no items", got)
	}
}

// Items turned off between rounds leave no item vote open in the next round, and none can be cast:
// no item drops after it.
func TestChangeSettings_ItemsTurnedOff_NoVote(t *testing.T) {
	t.Parallel()
	v := newVoteTest(t)
	v.room.setGameMaster("killer")
	if len(v.candidates()) == 0 {
		t.Fatal("round 1 has no vote")
	}
	v.kill("killer", "victim")
	v.assertPhase(types.MatchPhaseRoundOver, 1)
	mustChange(t, v.room, "killer", func(settings *types.RoomSettings) {
		settings.ItemDrops = false
		settings.ItemKinds = nil
		settings.ItemDropIntervalSec = nil
	})
	v.endRoundWait()
	v.playRound(2)
	v.room.simLock.Lock()
	info := v.room.itemVoteInfo()
	v.room.simLock.Unlock()
	if info != nil {
		t.Errorf("round 2 has the item vote %+v after items were turned off, want none", info)
	}
	if v.room.castItemVote("victim", game_objects.ItemKinds()[0].Kind) {
		t.Error("a vote counts after items were turned off")
	}
}

func TestChangeSettings_RoundsToWin(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		phase types.MatchPhase
		// startNext goes on from the change to the countdown of round 1 of the next match
		startNext func(m *matchTest)
	}{
		{types.MatchPhaseMatchOver, func(m *matchTest) { m.tick(matchOverTime) }},
		{types.MatchPhasePaused, func(m *matchTest) {
			if err := m.room.resumeMatch("killer"); err != nil {
				m.t.Fatalf("resume: %v", err)
			}
		}},
		{types.MatchPhaseWaiting, func(m *matchTest) { m.tick(0) }},
	} {
		t.Run(string(tt.phase), func(t *testing.T) {
			t.Parallel()
			m := matchInPhase(t, tt.phase)
			mustChange(t, m.room, "killer", func(settings *types.RoomSettings) { settings.RoundsToWin = 2 })
			tt.startNext(m)
			if got := m.room.match.roundsToWin; got != 2 {
				t.Fatalf("the next match counts to %d after the change, want 2", got)
			}
			m.playRound(1)
			m.kill("killer", "victim")
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			m.endRoundWait()
			m.playRound(2)
			m.kill("killer", "victim")
			m.assertPhase(types.MatchPhaseMatchOver, 2)
		})
	}

	t.Run("lowered below a player's wins during a round: the scores stay, and the next win at the new count wins", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting)
		mustChange(t, m.room, "killer", func(settings *types.RoomSettings) { settings.RoundsToWin = 5 })
		players := []string{"killer", "victim"}
		m.tick(0)
		for round := 1; round <= 3; round++ {
			m.winRound(round, "killer", players)
			m.endRoundWait()
		}
		m.playRound(4)
		mustChange(t, m.room, "killer", func(settings *types.RoomSettings) { settings.RoundsToWin = 2 })
		// The round of the change counts to 5 still
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseRoundOver, 4)
		m.assertWins(map[string]int{"killer": 4})
		m.endRoundWait()
		if got := m.room.match.roundsToWin; got != 2 {
			t.Fatalf("round 5 counts to %d, want 2", got)
		}
		if got := m.room.matchInfo().RoundsToWin; got != 2 {
			t.Errorf("match carries roundsToWin %d in round 5, want 2", got)
		}
		m.assertWins(map[string]int{"killer": 4})
		// A win that leaves its winner below the count is no match win
		m.playRound(5)
		m.kill("victim", "killer")
		m.assertPhase(types.MatchPhaseRoundOver, 5)
		m.assertWins(map[string]int{"killer": 4, "victim": 1})
		m.endRoundWait()
		m.playRound(6)
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseMatchOver, 6)
		m.assertWinner("killer")
	})

	t.Run("invalid counts and teams", func(t *testing.T) {
		t.Parallel()
		matchRoom, _ := newManualClockRoom(t, nil, WithRounds(3))
		matchRoom.setGameMaster("killer")
		for _, tc := range []struct {
			name string
			edit func(*types.RoomSettings)
			want string
		}{
			{"above the most", func(s *types.RoomSettings) { s.RoundsToWin = MaxRoundsToWin + 1 }, "roundsToWin must be between 0 and 10"},
			{"teams in free play", func(s *types.RoomSettings) { roundsTo(0)(s); s.Teams = true }, "teams requires roundsToWin or stepped"},
		} {
			settings := roomSettings(matchRoom)
			tc.edit(settings)
			if err := matchRoom.validateSettings(settings); err == nil || err.Error() != tc.want {
				t.Errorf("%s: error %v, want %q", tc.name, err, tc.want)
			}
		}
	})
}

// doRaw sends a request with a raw body to the server of a siemTest, and returns the status and
// the error of the answer.
func (st *siemTest) doRaw(method, path, token string, body []byte) (int, string) {
	st.t.Helper()
	req := httptest.NewRequest(method, path, bytes.NewReader(body))
	if token != "" {
		req.Header.Set("X-Player-Token", token)
	}
	rr := httptest.NewRecorder()
	st.http.Config.Handler.ServeHTTP(rr, req)
	var response struct {
		Success bool   `json:"success"`
		Error   string `json:"error"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		st.t.Fatalf("%s %s: status %d, body %s", method, path, rr.Code, rr.Body.String())
	}
	if response.Success != (rr.Code == http.StatusOK) {
		st.t.Errorf("%s %s: status %d with success %v", method, path, rr.Code, response.Success)
	}
	return rr.Code, response.Error
}

// deniedEvent is the SIEM event of a denied access to a room.
func deniedEvent(operation deniedOperation, reason deniedReason, room *GameRoom) siemEvent {
	return siemEvent{"towerfall.access.denied", map[string]any{"operation": string(operation), "reason": string(reason), "room.id": room.ID}}
}

func TestHandleChangeSettings(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	created, room := st.create(freePlayRequest)
	second := joinRoom(t, st.server, created, "second", false)
	spectator := joinRoom(t, st.server, created, "spectator", true)
	trainingCreated, trainingRoom := st.create(CreateGameHTTPRequest{PlayerName: "trainer", RoomName: "training", MapType: "default", TrainingMode: true})
	trainingSecond := joinRoom(t, st.server, trainingCreated, "second", false)
	st.take()

	initial := roomSettings(room)
	spikesOff := cloneSettings(initial)
	spikesOff.DisabledFeatures = []string{FeatureSpikes}
	valid, err := json.Marshal(spikesOff)
	if err != nil {
		t.Fatal(err)
	}
	invalid := []byte(`{"disabledFeatures": ["dash"]}`)
	teamsInFreePlay := []byte(`{"roundsToWin": 0, "teams": true, "mapRotation": false, "suddenDeath": false, "itemDrops": false}`)
	noJSON := []byte(`spikes off`)
	tooLarge := []byte(`{"itemKinds": ["` + strings.Repeat("a", maxSettingsBodyBytes) + `"]}`)
	path := func(roomID string) string { return "/api/rooms/" + roomID + "/settings" }

	const missing = "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)"
	for _, tt := range []struct {
		name   string
		roomID string
		token  string
		body   []byte
		status int
		err    string
		want   []siemEvent
	}{
		{"another player", room.ID, second.PlayerToken, valid, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedChangeSettings, deniedNotGameMaster, room)}},
		{"another player with an invalid body", room.ID, second.PlayerToken, invalid, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedChangeSettings, deniedNotGameMaster, room)}},
		{"a spectator", room.ID, spectator.PlayerToken, valid, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedChangeSettings, deniedNotGameMaster, room)}},
		{"no token", room.ID, "", valid, 401, missing, []siemEvent{deniedEvent(deniedChangeSettings, deniedMissingToken, room)}},
		{"a token of nobody in the room", room.ID, "wrong", valid, 403, "Player token is not authorized for this room", []siemEvent{deniedEvent(deniedChangeSettings, deniedInvalidToken, room)}},
		{"another player of a training room", trainingRoom.ID, trainingSecond.PlayerToken, valid, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedChangeSettings, deniedNotGameMaster, trainingRoom)}},
		{"the game master of a training room", trainingRoom.ID, trainingCreated.PlayerToken, valid, 409, "A training room has no settings", nil},
		{"a body over 1 MiB", room.ID, created.PlayerToken, tooLarge, 400, "Invalid request format", nil},
		{"no JSON", room.ID, created.PlayerToken, noJSON, 400, "Invalid request format", nil},
		{"invalid settings", room.ID, created.PlayerToken, invalid, 400, `disabledFeatures has an unknown feature "dash"`, nil},
		{"teams in free play", room.ID, created.PlayerToken, teamsInFreePlay, 400, "teams requires roundsToWin or stepped", nil},
		{"an unknown room", "no-such-room", created.PlayerToken, valid, 404, "Room not found", nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			status, message := st.doRaw(http.MethodPut, path(tt.roomID), tt.token, tt.body)
			if status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			st.assertEvents(t, tt.want...)
			if got := roomSettings(room); !reflect.DeepEqual(got, initial) {
				t.Errorf("the settings are %+v, want them unchanged", got)
			}
			if got := roomSettings(trainingRoom); got != nil {
				t.Errorf("the training room has the settings %+v, want none", got)
			}
		})
	}

	t.Run("the game master", func(t *testing.T) {
		if status, message := st.doRaw(http.MethodPut, path(room.ID), created.PlayerToken, valid); status != 200 || message != "" {
			t.Fatalf("status %d with error %q, want 200", status, message)
		}
		st.assertEvents(t)
		if got := roomSettings(room); !reflect.DeepEqual(got, spikesOff) {
			t.Errorf("the settings are %+v, want %+v", got, spikesOff)
		}
	})
}

// fullUpdatesFor reads the updates that reach the connection for d, and returns how many of them
// are full. A room sends an update every tick while a player stands, so the reads do not wait
// long.
func (c *playerClient) fullUpdatesFor(d time.Duration) int {
	c.t.Helper()
	full := 0
	for deadline := time.Now().Add(d); time.Now().Before(deadline); {
		if update, _ := c.nextGameState(2 * time.Second); update.FullUpdate {
			full++
		}
	}
	return full
}

func TestChangeSettings_RoundTrip(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	// A match room that waits for a second player, without items, so that nothing happens in it
	created, room := st.create(CreateGameHTTPRequest{
		PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 3, MapRotation: true,
		DisabledFeatures: []string{FeatureAwards, FeatureSpikes},
	})
	client := st.connect(room, created.PlayerID, created.PlayerToken)
	update := client.fullUpdateWhere(5*time.Second, func(update types.GameUpdate) bool { return update.Settings != nil })
	// Joins and connections send full updates of their own; then only the ticks send updates
	for client.fullUpdatesFor(500*time.Millisecond) > 0 {
	}
	before := roomSettings(room)

	sent, err := json.Marshal(update.Settings)
	if err != nil {
		t.Fatal(err)
	}
	path := "/api/rooms/" + room.ID + "/settings"
	if status, message := st.doRaw(http.MethodPut, path, created.PlayerToken, sent); status != 200 {
		t.Fatalf("the settings sent back: status %d with error %q, want 200", status, message)
	}
	if got := roomSettings(room); !reflect.DeepEqual(got, before) {
		t.Errorf("the settings are %+v after they were sent back, want %+v", got, before)
	}
	if full := client.fullUpdatesFor(500 * time.Millisecond); full != 0 {
		t.Errorf("the settings sent back unchanged sent %d full updates, want none", full)
	}

	// A change sends a full update at once
	update.Settings.SuddenDeath = true
	if sent, err = json.Marshal(update.Settings); err != nil {
		t.Fatal(err)
	}
	if status, message := st.doRaw(http.MethodPut, path, created.PlayerToken, sent); status != 200 {
		t.Fatalf("a change: status %d with error %q, want 200", status, message)
	}
	changed := client.fullUpdateWhere(2*time.Second, func(types.GameUpdate) bool { return true })
	if changed.Settings == nil || !changed.Settings.SuddenDeath {
		t.Errorf("the full update after a change has the settings %+v, want sudden death", changed.Settings)
	}
}

// Changes of settings race ticks that start rounds and the game master's exit, renames through the
// HTTP handler race rejoins through the WebSocket handler, HTTP joins and full updates, and changes
// of the mode and the map race ticks that start rounds, joins, leaves, resets, validations and full
// updates. Run under the race detector (task be:test:race).
func TestChangeSettings_Concurrent(t *testing.T) {
	t.Parallel()
	t.Run("renames", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		created, room := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default", RoundsToWin: 3})
		// The second player starts the match, so that renames come during rounds too
		second := joinRoom(t, st.server, created, "second", false)
		secondPlayer := &ConnectedPlayer{ID: second.PlayerID, Token: second.PlayerToken}
		path := "/api/rooms/" + room.ID + "/settings"
		names := []string{"first", "second", "third"}
		known := append(slices.Clone(names), "room")
		// The workers report failures with t.Errorf and go on, as t.Fatalf would end only the worker
		rename := func(name string, suddenDeath bool) (int, error) {
			body, err := json.Marshal(map[string]any{"roomName": name, "roundsToWin": 3, "mapRotation": false, "suddenDeath": suddenDeath, "itemDrops": false})
			if err != nil {
				return 0, err
			}
			return serveStatus(st, http.MethodPut, path, created.PlayerToken, body)
		}

		runConcurrently(4, func(i int) {
			for j := range 20 {
				switch i {
				case 0:
					// During a round the name changes at once, and the rest waits for the next round
					if status, err := rename(names[j%len(names)], j%2 == 1); err != nil || status != http.StatusOK {
						t.Errorf("rename: status %d, error %v", status, err)
					}
				case 1:
					// A rejoin through the WebSocket handler
					if name, err := rejoinRoomName(st.http.URL, room, secondPlayer); err != nil {
						t.Errorf("rejoin: %v", err)
					} else if !slices.Contains(known, name) {
						t.Errorf("a rejoin names the room %q", name)
					}
				case 2:
					// A join through the HTTP handler
					body, err := json.Marshal(JoinGameHTTPRequest{
						PlayerName: fmt.Sprintf("joined-%d", j), RoomCode: created.RoomCode, RoomPassword: created.RoomPassword, IsSpectator: j%2 == 0,
					})
					if err != nil {
						t.Errorf("join: %v", err)
						continue
					}
					if status, err := serveStatus(st, http.MethodPost, "/api/joinGame", "", body); err != nil || (status != http.StatusOK && status != http.StatusConflict) {
						t.Errorf("join: status %d, error %v", status, err)
					}
				case 3:
					if settings := fullUpdate(room).Settings; settings == nil || !slices.Contains(known, settings.RoomName) {
						t.Errorf("a full update has the settings %+v, want a known name", settings)
					}
				}
			}
		})

		// The room's own settings with a new name, so that it is a rename in any phase
		last := fullUpdate(room).Settings
		last.RoomName = "final"
		body, err := json.Marshal(last)
		if err != nil {
			t.Fatal(err)
		}
		if status, message := st.doRaw(http.MethodPut, path, created.PlayerToken, body); status != http.StatusOK {
			t.Fatalf("the last rename: status %d with error %q, want 200", status, message)
		}
		if name, err := rejoinRoomName(st.http.URL, room, secondPlayer); err != nil || name != "final" {
			t.Errorf("a rejoin after the rename names the room %q with error %v, want %q", name, err, "final")
		}
		if name := fullUpdate(room).Settings.RoomName; name != "final" {
			t.Errorf("a full update after the rename names the room %q, want %q", name, "final")
		}
	})
	t.Run("modes and maps", func(t *testing.T) {
		t.Parallel()
		for range 10 {
			room, clock := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb), withWallClock(newWallClock().Now))
			room.setGameMaster("killer")
			room.setConnectedPlayers(map[string]bool{"killer": true, "victim": true})
			free := roomSettings(room)
			options := []*types.RoomSettings{
				free,
				edited(free, roundsTo(3)),
				edited(free, func(settings *types.RoomSettings) { roundsTo(1)(settings); settings.MapType = "keep" }),
				edited(free, mapChosen("default")),
				edited(free, func(settings *types.RoomSettings) { roundsTo(2)(settings); settings.MapRotation = true }),
			}

			runConcurrently(6, func(i int) {
				switch i {
				case 0:
					// Each tick moves on half a second, so rounds end and new ones start
					for range 400 {
						clock.Advance(500 * time.Millisecond)
						applyEvent(room, roomTick(room))
					}
				case 1:
					for j := range 30 {
						id := fmt.Sprintf("joined-%d", j)
						if err := room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id + "-token"}); err != nil {
							t.Errorf("join: %v", err)
						}
						runtime.Gosched()
						room.RemovePlayer(id)
					}
				case 2:
					for range 100 {
						if err := room.resetFreePlay(); err != nil && !errors.Is(err, errResetMatch) {
							t.Errorf("reset: unexpected error %v", err)
						}
					}
				case 3:
					for j := range 200 {
						if err := room.validateSettings(options[j%len(options)]); err != nil {
							t.Errorf("validation of %+v: %v", options[j%len(options)], err)
						}
						_ = roomModeAttribute(room)
						if update := fullUpdate(room); (update.Match != nil) != (update.Settings.RoundsToWin > 0) {
							t.Errorf("a full update has match %+v with the settings %+v", update.Match, update.Settings)
						}
					}
				default:
					for j := range 200 {
						if _, err := room.changeSettings(room.GameMasterID(), cloneSettings(options[(i+j)%len(options)])); err != nil {
							t.Errorf("change: unexpected error %v", err)
						}
					}
				}
			})

			room.simLock.Lock()
			inMatch, roundsToWin := room.match != nil, room.settings.RoundsToWin
			room.simLock.Unlock()
			if inMatch != (roundsToWin > 0) || room.IsMatchRoom() != inMatch {
				t.Fatalf("the room has a match = %v and is a match room = %v with roundsToWin %d", inMatch, room.IsMatchRoom(), roundsToWin)
			}
		}
	})
	t.Run("teams", func(t *testing.T) {
		t.Parallel()
		movers := []string{"victim", "third", "fourth"}
		for range 10 {
			room, clock := newManualClockRoom(t, nil, WithRounds(2), withWallClock(newWallClock().Now))
			addPlayer(t, room, "third")
			addPlayer(t, room, "fourth")
			room.setGameMaster("killer")
			room.setConnectedPlayers(map[string]bool{"killer": true, "victim": true, "third": true, "fourth": true})
			solo := roomSettings(room)
			options := []*types.RoomSettings{
				solo,
				edited(solo, teamsTo(true)),
				edited(solo, roundsTo(0)),
				edited(solo, func(settings *types.RoomSettings) { roundsTo(3)(settings); settings.Teams = true }),
			}

			runConcurrently(7, func(i int) {
				switch i {
				case 0:
					// Each tick moves on half a second, so rounds end and new ones start
					for range 400 {
						clock.Advance(500 * time.Millisecond)
						applyEvent(room, roomTick(room))
					}
				case 1:
					for j := range 30 {
						id := fmt.Sprintf("joined-%d", j)
						if err := room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id + "-token"}); err != nil {
							t.Errorf("join: %v", err)
						}
						runtime.Gosched()
						room.RemovePlayer(id)
					}
				case 2:
					// A player's own switch, refused without an answer when the room forbids it
					for j := range 200 {
						room.switchTeam(movers[j%len(movers)])
					}
				case 3:
					// A move of the game master, refused when the room's state forbids it
					for j := range 200 {
						_, err := room.movePlayerTeam(room.GameMasterID(), movers[j%len(movers)], game_objects.Team1+j%2)
						var conflict roomConflict
						if err != nil && !errors.As(err, &conflict) {
							t.Errorf("move: unexpected error %v", err)
						}
					}
				case 4:
					for range 200 {
						update := fullUpdate(room)
						if (update.Match != nil) != (update.Settings.RoundsToWin > 0) {
							t.Errorf("a full update has match %+v with the settings %+v", update.Match, update.Settings)
						}
					}
				default:
					for j := range 200 {
						if _, err := room.changeSettings(room.GameMasterID(), cloneSettings(options[(i+j)%len(options)])); err != nil {
							t.Errorf("change: unexpected error %v", err)
						}
					}
				}
			})

			room.simLock.Lock()
			hasTeams := room.match != nil && room.match.teams
			consistent := (room.match != nil) == (room.settings.RoundsToWin > 0) && hasTeams == room.settings.Teams
			settings := cloneSettings(room.settings)
			room.simLock.Unlock()
			if !consistent {
				t.Fatalf("the room has teams = %v with the settings %+v", hasTeams, settings)
			}
			if hasTeams {
				for id, team := range teamsOf(room) {
					if team != game_objects.Team1 && team != game_objects.Team2 {
						t.Errorf("%s is on team %d in a room with teams", id, team)
					}
				}
			} else {
				assertNoTeams(t, room)
			}
		}
	})
	for range 20 {
		room, clock := newManualClockRoom(t, nil, WithRounds(3), WithItemDrops(constants.ItemKindBomb), withWallClock(newWallClock().Now))
		addPlayer(t, room, "third")
		room.setGameMaster("killer")
		room.setConnectedPlayers(map[string]bool{"killer": true, "victim": true, "third": true})

		initial := roomSettings(room)
		suddenDeath := cloneSettings(initial)
		suddenDeath.SuddenDeath = true
		suddenDeath.MapRotation = true
		suddenDeath.DisabledFeatures = []string{FeatureComebackShields, FeatureSpikes}
		fewerRounds := cloneSettings(initial)
		fewerRounds.RoundsToWin = 2
		fewerRounds.ItemDrops = false
		fewerRounds.ItemDropIntervalSec = nil
		options := []*types.RoomSettings{initial, suddenDeath, fewerRounds}

		runConcurrently(5, func(i int) {
			switch i {
			case 0:
				// Each tick moves on half a second, so the rounds run out and new ones start
				for range 400 {
					clock.Advance(500 * time.Millisecond)
					applyEvent(room, roomTick(room))
				}
			case 1:
				for range 50 {
					runtime.Gosched()
				}
				room.RemovePlayer("killer")
			default:
				for j := range 200 {
					settings := cloneSettings(options[(i+j)%len(options)])
					_, err := room.changeSettings(room.GameMasterID(), settings)
					var conflict roomConflict
					if err != nil && !errors.Is(err, errNotGameMaster) && !errors.As(err, &conflict) {
						t.Errorf("change: unexpected error %v", err)
					}
				}
			}
		})

		room.simLock.Lock()
		settings := cloneSettings(room.settings)
		roundsToWin, suddenDeathOn := room.match.roundsToWin, room.match.suddenDeath
		itemsOn := room.itemDropsOn()
		room.simLock.Unlock()
		if !slices.ContainsFunc(options, func(option *types.RoomSettings) bool { return reflect.DeepEqual(option, settings) }) {
			t.Fatalf("the settings are %+v, want one of the changes", settings)
		}
		if roundsToWin != settings.RoundsToWin || suddenDeathOn != settings.SuddenDeath || itemsOn != settings.ItemDrops {
			t.Fatalf("the match counts to %d with sudden death %v and items %v, want the settings %+v", roundsToWin, suddenDeathOn, itemsOn, settings)
		}
	}
}

// serveStatus sends a request with a raw body to the server of a siemTest and returns the status of
// the answer. It reports failures as errors rather than through t, so that a worker goroutine may
// call it.
func serveStatus(st *siemTest, method, path, token string, body []byte) (int, error) {
	req := httptest.NewRequest(method, path, bytes.NewReader(body))
	if token != "" {
		req.Header.Set("X-Player-Token", token)
	}
	rr := httptest.NewRecorder()
	st.http.Config.Handler.ServeHTTP(rr, req)
	var response struct {
		Success bool `json:"success"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &response); err != nil {
		return rr.Code, fmt.Errorf("%s %s: status %d, body %s: %w", method, path, rr.Code, rr.Body.String(), err)
	}
	return rr.Code, nil
}

// rejoinRoomName opens a connection to the server at url, rejoins room as player on it once, and
// returns the room's name in the reply, or the server's error when it refuses the rejoin. It reports failures as errors rather than through t, so
// that a worker goroutine may call it.
func rejoinRoomName(url string, room *GameRoom, player *ConnectedPlayer) (string, error) {
	ws, resp, err := websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(url, "http")+"/ws", nil)
	if err != nil {
		return "", fmt.Errorf("dial: %w", err)
	}
	_ = resp.Body.Close()
	defer func() { _ = ws.Close() }()
	payload, err := json.Marshal(types.RejoinGameRequest{RoomID: room.ID, PlayerID: player.ID, PlayerToken: player.Token})
	if err != nil {
		return "", err
	}
	if err := ws.WriteJSON(types.Message{Type: "RejoinGame", Payload: payload}); err != nil {
		return "", fmt.Errorf("send RejoinGame: %w", err)
	}
	if err := ws.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return "", err
	}
	for {
		var msg types.Message
		if err := ws.ReadJSON(&msg); err != nil {
			return "", fmt.Errorf("waiting for RejoinGameResponse: %w", err)
		}
		if msg.Type == "RejoinGameResponse" {
			var response types.RejoinGameResponse
			if err := json.Unmarshal(msg.Payload, &response); err != nil {
				return "", fmt.Errorf("RejoinGameResponse: %w", err)
			}
			if !response.Success {
				return "", fmt.Errorf("the rejoin was refused: %s", response.Error)
			}
			return response.RoomName, nil
		}
	}
}

func TestPeers_ChangeSettings(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	owner, other := pods[0], pods[1]
	room, player := owner.addRoom(t)
	settings := roomSettings(room)
	settings.DisabledFeatures = []string{FeatureJumpPads}
	body, err := json.Marshal(settings)
	if err != nil {
		t.Fatal(err)
	}

	wrong := peerRequest{method: http.MethodPut, path: "/api/rooms/" + room.ID + "/settings", body: string(body), header: map[string]string{"X-Player-Token": "wrong"}}
	wrong.do(t, other.url).checkError(t, http.StatusForbidden, "Player token is not authorized for this room")

	request := peerRequest{method: http.MethodPut, path: "/api/rooms/" + room.ID + "/settings", body: string(body), header: map[string]string{"X-Player-Token": player.Token}}
	got := request.do(t, other.url)
	if got.status != http.StatusOK || got.body["success"] != true {
		t.Fatalf("got %d %v, want the change accepted", got.status, got.body)
	}
	got.checkCORS(t)
	if after := roomSettings(room); !reflect.DeepEqual(after, settings) {
		t.Errorf("the room on its owner has the settings %+v, want %+v", after, settings)
	}
}

func TestPause_MatchOver_Resume(t *testing.T) {
	t.Parallel()
	// The killer dashes, so the match it wins has an award
	m := matchInPhase(t, types.MatchPhasePlaying, WithRounds(1))
	dash(m.room, "killer")
	m.kill("killer", "victim")
	m.assertPhase(types.MatchPhaseMatchOver, 1)
	m.room.simLock.Lock()
	awards := slices.Clone(m.room.match.awards)
	m.room.simLock.Unlock()
	if len(awards) == 0 {
		t.Fatal("the match has no awards")
	}

	if err := m.room.pauseMatch("killer"); err != nil {
		t.Fatalf("pause: %v", err)
	}
	if !m.room.matchPhaseUnsent() {
		t.Error("the pause is not sent in the next update")
	}
	m.tick(3 * matchOverTime)
	m.assertPhase(types.MatchPhasePaused, 1)
	m.assertWinner("killer")
	info := fullUpdate(m.room).Match
	if info.Phase != types.MatchPhasePaused || !reflect.DeepEqual(info.Awards, awards) {
		t.Errorf("the update during the pause has phase %s and awards %v, want paused and %v", info.Phase, info.Awards, awards)
	}
	// Who joins during the pause waits for the next round, as in match_over
	m.join("late")
	m.assertDead("late", true)

	mustChange(t, m.room, "killer", func(settings *types.RoomSettings) {
		settings.RoundsToWin = 2
		settings.SuddenDeath = true
	})
	if err := m.room.resumeMatch("killer"); err != nil {
		t.Fatalf("resume: %v", err)
	}
	m.assertPhase(types.MatchPhaseCountdown, 1)
	m.assertPlaced("killer", "victim", "late")
	m.playRound(1)
	m.room.simLock.Lock()
	lava, roundsToWin := m.room.lavaInfo(), m.room.match.roundsToWin
	m.room.simLock.Unlock()
	if lava == nil || roundsToWin != 2 {
		t.Errorf("the new match has lava %+v and counts to %d, want sudden death and 2", lava, roundsToWin)
	}
}

func TestPause_GameMasterLeaves(t *testing.T) {
	t.Parallel()

	t.Run("the game master exits and two players are left", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePaused)
		m.join("third")
		m.room.RemovePlayer("killer")
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhaseCountdown, 1)
	})

	t.Run("the game master exits and one player is left", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePaused)
		m.room.RemovePlayer("killer")
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhaseWaiting, 0)
	})

	t.Run("the game master has had no connection for 30 s", func(t *testing.T) {
		t.Parallel()
		wall := newWallClock()
		m := matchInPhase(t, types.MatchPhasePaused, withWallClock(wall.Now))
		m.room.setConnectedPlayers(map[string]bool{"killer": true, "victim": true})
		m.room.setConnectedPlayers(map[string]bool{"victim": true})
		wall.Advance(GameMasterTimeout - time.Second)
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhasePaused, 1)

		wall.Advance(time.Second)
		if !m.room.updateGameMaster() || m.room.GameMasterID() != "victim" {
			t.Fatalf("the game master is %q 30 s after it lost its connection, want victim", m.room.GameMasterID())
		}
		m.tick(testTickInterval)
		m.assertPhase(types.MatchPhaseCountdown, 1)
	})
}

func TestHandlePause(t *testing.T) {
	t.Parallel()
	st := newSIEMTest(t)
	freeCreated, freeRoom := st.create(freePlayRequest)
	second := joinRoom(t, st.server, freeCreated, "second", false)
	matchCreated, matchRoom := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "match", MapType: "default", RoundsToWin: 3})
	st.take()
	path := func(room *GameRoom, action string) string { return "/api/rooms/" + room.ID + "/" + action }

	for _, tt := range []struct {
		name   string
		room   *GameRoom
		action string
		token  string
		status int
		err    string
		want   []siemEvent
	}{
		{"pause in free play", freeRoom, "pause", freeCreated.PlayerToken, 409, string(errNoMatch), nil},
		{"resume in free play", freeRoom, "resume", freeCreated.PlayerToken, 409, string(errNoMatch), nil},
		{"pause while waiting", matchRoom, "pause", matchCreated.PlayerToken, 409, string(errPauseOutsideMatchOver), nil},
		{"resume while waiting", matchRoom, "resume", matchCreated.PlayerToken, 409, string(errNotPaused), nil},
		{"pause by another player", freeRoom, "pause", second.PlayerToken, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedPause, deniedNotGameMaster, freeRoom)}},
		{"resume by another player", freeRoom, "resume", second.PlayerToken, 403, notGameMasterMessage, []siemEvent{deniedEvent(deniedResume, deniedNotGameMaster, freeRoom)}},
		{"pause without token", matchRoom, "pause", "", 401, "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)", []siemEvent{deniedEvent(deniedPause, deniedMissingToken, matchRoom)}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			status, message := st.doRaw(http.MethodPost, path(tt.room, tt.action), tt.token, nil)
			if status != tt.status || message != tt.err {
				t.Errorf("status %d with error %q, want %d with %q", status, message, tt.status, tt.err)
			}
			st.assertEvents(t, tt.want...)
		})
	}

	t.Run("pause at the end of a match, and resume", func(t *testing.T) {
		matchRoom.simLock.Lock()
		matchRoom.match.enter(types.MatchPhaseMatchOver, matchRoom.clock.Now())
		matchRoom.simLock.Unlock()
		if status, message := st.doRaw(http.MethodPost, path(matchRoom, "pause"), matchCreated.PlayerToken, nil); status != 200 {
			t.Fatalf("pause: status %d with error %q, want 200", status, message)
		}
		matchRoom.simLock.Lock()
		phase := matchRoom.match.phase
		matchRoom.simLock.Unlock()
		if phase != types.MatchPhasePaused {
			t.Fatalf("phase %s after the pause, want paused", phase)
		}
		if status, message := st.doRaw(http.MethodPost, path(matchRoom, "resume"), matchCreated.PlayerToken, nil); status != 200 {
			t.Fatalf("resume: status %d with error %q, want 200", status, message)
		}
		if status, message := st.doRaw(http.MethodPost, path(matchRoom, "resume"), matchCreated.PlayerToken, nil); status != 409 || message != string(errNotPaused) {
			t.Errorf("a second resume: status %d with error %q, want 409", status, message)
		}
		st.assertEvents(t)
	})
}

// mapChosen returns an edit of settings that chooses the map of mapType.
func mapChosen(mapType string) func(*types.RoomSettings) {
	return func(settings *types.RoomSettings) { settings.MapType = mapType }
}

// The game master chooses a map: in free play, and in a match room in waiting or paused, the room
// starts over on it at once, and during a round it is the next round's map, with map rotation on
// or off. An unknown map is refused and changes nothing.
func TestChangeSettings_Map(t *testing.T) {
	t.Parallel()
	const chosenType = "keep"

	t.Run("in free play the room starts over on the map at once", func(t *testing.T) {
		t.Parallel()
		room, _ := newManualClockRoom(t, nil, WithItemDrops(constants.ItemKindBomb))
		room.setGameMaster("killer")
		chosen := room.mapOfType(chosenType)
		if chosen == nil || chosen == room.currentMap() {
			t.Fatalf("the room has no map %q other than its own", chosenType)
		}
		killer := roomPlayer(t, room, "killer")
		placeArrow(room, "grounded", killer, 300, 200, true)
		placeArrow(room, "flying", killer, 400, 200, false)
		room.simLock.Lock()
		room.itemDrops.item = game_objects.NewItemGameObject("item", constants.ItemKindBomb, 500, 200)
		room.addObject(room.itemDrops.item)
		room.simLock.Unlock()
		roomPlayer(t, room, "victim").SetState(constants.StateDead, true)
		before := roomSettings(room)

		mustChange(t, room, "killer", mapChosen(chosenType))
		if got := room.currentMap(); got != chosen {
			t.Fatalf("the room is on %q after the change, want %q", got.GetName(), chosen.GetName())
		}
		if flying, grounded := usableArrows(room); flying+grounded != 0 {
			t.Errorf("%d arrows from the old map are left", flying+grounded)
		}
		if items := roomItems(room); len(items) != 0 {
			t.Errorf("%d items from the old map are left", len(items))
		}
		for _, id := range []string{"killer", "victim"} {
			if playerDead(t, roomPlayer(t, room, id)) {
				t.Errorf("%s is dead on the new map", id)
			}
			playerSpawn(t, room, id)
		}
		// The map is no setting
		if got := roomSettings(room); !reflect.DeepEqual(got, before) {
			t.Errorf("the settings are %+v after the map changed, want %+v", got, before)
		}
		update := fullUpdate(room)
		if update.Settings.MapType != "" || update.PendingSettings != nil || update.MapTheme != chosen.GetTheme() {
			t.Errorf("the full update has settings %+v, pendingSettings %+v and theme %q, want no mapType, none waiting and %q",
				update.Settings, update.PendingSettings, update.MapTheme, chosen.GetTheme())
		}
		// Settings without a map keep it
		mustChange(t, room, "killer", featureTurnedOff(FeatureSpikes))
		if got := room.currentMap(); got != chosen {
			t.Errorf("the room is on %q after a change without a map, want %q", got.GetName(), chosen.GetName())
		}
	})

	for _, rotation := range []bool{false, true} {
		t.Run(fmt.Sprintf("during a round the map is the next round's, rotation %v", rotation), func(t *testing.T) {
			t.Parallel()
			var opts []RoomOption
			if rotation {
				opts = append(opts, WithMapRotation())
			}
			m := matchInPhase(t, types.MatchPhasePlaying, opts...)
			first := m.room.currentMap()
			chosen := m.room.mapOfType(chosenType)
			before := roomSettings(m.room)
			mustChange(t, m.room, "killer", mapChosen(chosenType))
			if got := m.room.currentMap(); got != first {
				t.Fatalf("the round of the change is on %q, want %q", got.GetName(), first.GetName())
			}
			if got := pendingOf(m.room); got == nil || got.MapType != chosenType {
				t.Fatalf("the settings that wait are %+v, want mapType %q", got, chosenType)
			}
			if got := fullUpdate(m.room).PendingSettings; got == nil || got.MapType != chosenType {
				t.Errorf("a full update has pendingSettings %+v, want mapType %q", got, chosenType)
			}
			m.toNextRound(types.MatchPhasePlaying)
			if got := m.room.currentMap(); got != chosen {
				t.Fatalf("round 2 is on %q, want %q", got.GetName(), chosen.GetName())
			}
			m.assertPlaced("killer", "victim")
			if got := roomSettings(m.room); !reflect.DeepEqual(got, before) || pendingOf(m.room) != nil {
				t.Errorf("round 2 has the settings %+v with %+v waiting, want %+v and none", got, pendingOf(m.room), before)
			}
			// The choice is for one round: with rotation the next one draws another map
			m.playRound(2)
			m.kill("killer", "victim")
			m.endRoundWait()
			if got := m.room.currentMap(); (got == chosen) == rotation {
				t.Errorf("round 3 is on %q with rotation %v after round 2 on %q", got.GetName(), rotation, chosen.GetName())
			}
		})
	}

	for _, phase := range []types.MatchPhase{types.MatchPhaseWaiting, types.MatchPhasePaused} {
		t.Run(fmt.Sprintf("in %s the map is in place at once, and the next round keeps it with rotation on", phase), func(t *testing.T) {
			t.Parallel()
			m := matchInPhase(t, phase, WithMapRotation())
			chosen := m.room.mapOfType(chosenType)
			if chosen == m.room.currentMap() {
				t.Fatalf("the room is on %q already", chosenType)
			}
			mustChange(t, m.room, "killer", mapChosen(chosenType))
			if got := m.room.currentMap(); got != chosen {
				t.Fatalf("the room is on %q after the change, want %q", got.GetName(), chosen.GetName())
			}
			if phase == types.MatchPhasePaused {
				if err := m.room.resumeMatch("killer"); err != nil {
					t.Fatalf("resume: %v", err)
				}
			} else {
				m.tick(0)
			}
			m.assertPhase(types.MatchPhaseCountdown, 1)
			if got := m.room.currentMap(); got != chosen {
				t.Errorf("the next round is on %q, want %q", got.GetName(), chosen.GetName())
			}
		})
	}

	t.Run("a map chosen in match_over is the map of waiting when a player has left", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseMatchOver, WithMapRotation())
		chosen := m.room.mapOfType(chosenType)
		mustChange(t, m.room, "killer", mapChosen(chosenType))
		m.room.RemovePlayer("victim")
		m.tick(matchOverTime)
		m.assertPhase(types.MatchPhaseWaiting, 0)
		if got := m.room.currentMap(); got != chosen {
			t.Fatalf("waiting is on %q, want %q", got.GetName(), chosen.GetName())
		}
		m.join("victim")
		m.tick(0)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		if got := m.room.currentMap(); got != chosen {
			t.Errorf("the next round is on %q, want %q", got.GetName(), chosen.GetName())
		}
	})

	t.Run("an unknown mapType gets 400 and changes nothing", func(t *testing.T) {
		t.Parallel()
		st := newSIEMTest(t)
		created, room := st.create(CreateGameHTTPRequest{PlayerName: "first", RoomName: "room", MapType: "default"})
		first := room.currentMap()
		before := roomSettings(room)
		sent := cloneSettings(before)
		sent.MapType = "no_such_map"
		sent.DisabledFeatures = []string{FeatureSpikes}
		body, err := json.Marshal(sent)
		if err != nil {
			t.Fatal(err)
		}
		status, message := st.doRaw(http.MethodPut, "/api/rooms/"+room.ID+"/settings", created.PlayerToken, body)
		if want := `unknown mapType "no_such_map"`; status != http.StatusBadRequest || message != want {
			t.Errorf("status %d with error %q, want 400 with %q", status, message, want)
		}
		if got := roomSettings(room); !reflect.DeepEqual(got, before) || room.currentMap() != first {
			t.Errorf("the refused change left the settings %+v on %q, want %+v on %q", got, room.currentMap().GetName(), before, first.GetName())
		}

		// A known one is taken
		sent.MapType = chosenType
		if body, err = json.Marshal(sent); err != nil {
			t.Fatal(err)
		}
		if status, message := st.doRaw(http.MethodPut, "/api/rooms/"+room.ID+"/settings", created.PlayerToken, body); status != http.StatusOK {
			t.Fatalf("a known map: status %d with error %q, want 200", status, message)
		}
		if got := room.currentMap(); got != room.mapOfType(chosenType) {
			t.Errorf("the room is on %q, want %q", got.GetName(), chosenType)
		}
	})
}

// roundsTo returns an edit of settings that makes the room play matches to roundsToWin, or with 0
// free play, without the settings of a match.
func roundsTo(roundsToWin int) func(*types.RoomSettings) {
	return func(settings *types.RoomSettings) {
		settings.RoundsToWin = roundsToWin
		if roundsToWin == 0 {
			settings.MapRotation, settings.SuddenDeath, settings.Teams = false, false, false
		}
	}
}

// assertFreePlay checks that the room is in free play, with its match gone from the updates.
func assertFreePlay(t *testing.T, room *GameRoom) {
	t.Helper()
	room.simLock.Lock()
	inMatch := room.match != nil
	room.simLock.Unlock()
	if inMatch || room.IsMatchRoom() {
		t.Fatalf("the room has a match = %v, and is a match room = %v, want free play", inMatch, room.IsMatchRoom())
	}
	if update := fullUpdate(room); update.Match != nil || update.Settings.RoundsToWin != 0 {
		t.Errorf("a full update in free play has match %+v and roundsToWin %d, want neither", update.Match, update.Settings.RoundsToWin)
	}
}

// killInFreePlay makes killer shoot victim in free play, and reports whether the victim waits to
// respawn.
func killInFreePlay(t *testing.T, room *GameRoom, clock *simclock.ManualClock, killer, victim string) bool {
	t.Helper()
	m := &matchTest{t: t, room: room, clock: clock, arrows: len(victim)}
	m.kill(killer, victim)
	return roomPlayer(t, room, victim).RespawnPending()
}

// The game master switches a room between free play and matches: free play to a match at once,
// and a match to free play at the next round, or at once in waiting or paused. Every player's rule
// of respawn follows the mode, also of those who joined before the switch.
func TestChangeSettings_Mode(t *testing.T) {
	t.Parallel()

	t.Run("free play to a match with two players starts the countdown of round 1 at once, with the scores and stats at 0", func(t *testing.T) {
		t.Parallel()
		room, _ := newManualClockRoom(t, nil)
		room.setGameMaster("killer")
		room.RecordKill("killer")
		mustChange(t, room, "killer", roundsTo(3))
		m := &matchTest{t: t, room: room}
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertWins(map[string]int{})
		m.assertPlaced("killer", "victim")
		assertStats(t, room, "killer", PlayerStats{})
		if !room.IsMatchRoom() {
			t.Error("the room is no match room after the switch")
		}
		if info := fullUpdate(room).Match; info == nil || info.Phase != types.MatchPhaseCountdown || info.RoundsToWin != 3 {
			t.Errorf("a full update after the switch has match %+v, want the countdown of a match to 3", info)
		}
	})

	t.Run("free play to a match with one player waits for a second", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		room.setGameMaster("killer")
		room.RemovePlayer("victim")
		mustChange(t, room, "killer", roundsTo(3))
		m := &matchTest{t: t, room: room, clock: clock}
		m.assertPhase(types.MatchPhaseWaiting, 0)
		m.join("victim")
		m.tick(0)
		m.assertPhase(types.MatchPhaseCountdown, 1)
	})

	t.Run("a match to free play during a round lets it finish, then everyone respawns as in free play", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		m.join("late")
		m.assertDead("late", true)
		mustChange(t, m.room, "killer", roundsTo(0))
		if pending := pendingOf(m.room); pending == nil || pending.RoundsToWin != 0 {
			t.Fatalf("the settings that wait are %+v, want free play", pending)
		}
		m.kill("killer", "victim")
		m.assertPhase(types.MatchPhaseRoundOver, 1)
		// The round is over, and is shown as in a match until the next round
		if fullUpdate(m.room).Match == nil {
			t.Fatal("round_over has no match in the update")
		}
		m.tick(roundOverTime)
		assertFreePlay(t, m.room)
		m.assertPlaced("killer", "victim", "late")
		if !killInFreePlay(t, m.room, m.clock, "killer", "late") {
			t.Error("the player that joined during the match does not respawn in free play")
		}
		if !killInFreePlay(t, m.room, m.clock, "late", "victim") {
			t.Error("a player that joined before the switch does not respawn in free play")
		}
		runTicks(m.room, m.clock, time.Duration(constants.PlayerRespawnTimeSec*float64(time.Second))+testTickInterval)
		m.assertDead("late", false)
		m.assertDead("victim", false)
	})

	for _, phase := range []types.MatchPhase{types.MatchPhaseWaiting, types.MatchPhasePaused} {
		t.Run(fmt.Sprintf("a match to free play in %s is at once", phase), func(t *testing.T) {
			t.Parallel()
			m := matchInPhase(t, phase)
			mustChange(t, m.room, "killer", roundsTo(0))
			assertFreePlay(t, m.room)
			m.assertPlaced("killer", "victim")
			if pending := pendingOf(m.room); pending != nil {
				t.Errorf("the settings %+v wait, want none", pending)
			}
		})
	}

	t.Run("a room with teams switched to free play has none, and none when it plays matches again", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting, WithTeams())
		m.assertTeams(map[string]int{"killer": game_objects.Team1, "victim": game_objects.Team2})
		mustChange(t, m.room, "killer", roundsTo(0))
		assertFreePlay(t, m.room)
		// A player who joins after the switch gets no team either
		m.join("third")
		m.assertTeams(map[string]int{"killer": game_objects.NoTeam, "victim": game_objects.NoTeam, "third": game_objects.NoTeam})
		mustChange(t, m.room, "killer", roundsTo(2))
		m.assertPhase(types.MatchPhaseCountdown, 1)
		if m.room.match.teams || roomSettings(m.room).Teams {
			t.Error("the room has teams again after a switch back to matches")
		}
		m.join("fourth")
		m.assertTeams(map[string]int{"killer": game_objects.NoTeam, "victim": game_objects.NoTeam, "third": game_objects.NoTeam, "fourth": game_objects.NoTeam})
	})

	t.Run("switching there and back twice leaves one consistent state, and players who joined in either mode behave alike", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		room.setGameMaster("killer")
		m := &matchTest{t: t, room: room, clock: clock}
		players := []string{"killer", "victim"}
		for i := range 2 {
			joinedInFreePlay := fmt.Sprintf("free-%d", i)
			m.join(joinedInFreePlay)
			players = append(players, joinedInFreePlay)

			mustChange(t, room, "killer", roundsTo(3))
			m.assertPhase(types.MatchPhaseCountdown, 1)
			m.assertWins(map[string]int{})
			m.assertPlaced(players...)
			m.playRound(1)
			// In a round the dead stay dead, whenever they joined
			m.kill("killer", joinedInFreePlay)
			if roomPlayer(t, room, joinedInFreePlay).RespawnPending() {
				t.Fatalf("%s waits to respawn in a round", joinedInFreePlay)
			}
			joinedInMatch := fmt.Sprintf("match-%d", i)
			m.join(joinedInMatch)
			m.assertDead(joinedInMatch, true)
			players = append(players, joinedInMatch)

			mustChange(t, room, "killer", roundsTo(0))
			for _, id := range players {
				if id != "killer" && !playerDead(t, roomPlayer(t, room, id)) {
					m.kill("killer", id)
				}
			}
			m.assertPhase(types.MatchPhaseRoundOver, 1)
			m.tick(roundOverTime)
			assertFreePlay(t, room)
			m.assertPlaced(players...)
			for _, id := range []string{joinedInFreePlay, joinedInMatch} {
				if !killInFreePlay(t, room, clock, "killer", id) {
					t.Errorf("%s does not respawn in free play after switch %d", id, i+1)
				}
			}
			runTicks(room, clock, time.Duration(constants.PlayerRespawnTimeSec*float64(time.Second))+testTickInterval)
		}

		if got := roomSettings(room); got.RoundsToWin != 0 || pendingOf(room) != nil {
			t.Errorf("the room has the settings %+v with %+v waiting, want free play and none", got, pendingOf(room))
		}
		mustChange(t, room, "killer", roundsTo(2))
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertWins(map[string]int{})
		m.assertPlaced(players...)
		if got := room.match.roundsToWin; got != 2 {
			t.Errorf("the third match counts to %d, want 2", got)
		}
		for _, id := range players {
			assertStats(t, room, id, PlayerStats{})
		}
	})

	t.Run("free play cannot keep the choices of a match", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting)
		settings := roomSettings(m.room)
		roundsTo(0)(settings)
		settings.DisabledFeatures = []string{FeatureAwards}
		const want = `disabledFeatures has "awards", which requires roundsToWin`
		if err := m.room.validateSettings(settings); err == nil || err.Error() != want {
			t.Errorf("error %v, want %q", err, want)
		}
	})
}

// POST /api/rooms/{id}/reset follows the room's mode now: refused once the room plays matches,
// also while a switch to free play waits, and done again in free play.
func TestHandleResetGame_ModeSwitch(t *testing.T) {
	t.Parallel()
	server := NewServer()
	room, clock := newManualClockRoom(t, nil)
	room.setGameMaster("killer")
	server.roomManager.AddGameRoom(room) // no tick loop: the test sends every event
	m := &matchTest{t: t, room: room, clock: clock}
	reset := func() int {
		t.Helper()
		rr := doJSON(t, server.HandleResetGame, http.MethodPost, "/api/rooms/"+room.ID+"/reset", ResetGameHTTPRequest{},
			map[string]string{"X-Player-Token": "victim-token"})
		return rr.Code
	}
	if status := reset(); status != http.StatusOK {
		t.Fatalf("a reset in free play: status %d, want 200", status)
	}

	mustChange(t, room, "killer", roundsTo(3))
	if status := reset(); status != http.StatusConflict {
		t.Errorf("a reset in a room that has become a match: status %d, want 409", status)
	}
	m.playRound(1)
	mustChange(t, room, "killer", roundsTo(0))
	if status := reset(); status != http.StatusConflict {
		t.Errorf("a reset while a switch to free play waits: status %d, want 409", status)
	}
	m.assertPhase(types.MatchPhasePlaying, 1)

	m.kill("killer", "victim")
	m.tick(roundOverTime)
	assertFreePlay(t, room)
	if status := reset(); status != http.StatusOK {
		t.Errorf("a reset back in free play: status %d, want 200", status)
	}
}

// A map chosen together with a switch of mode: free play to a match starts the countdown of round 1
// on the map with the players held, and round 2 is drawn by rotation; a switch to free play that
// waits for the next round puts the map in place with it.
func TestChangeSettings_MapAndMode(t *testing.T) {
	t.Parallel()
	const chosenType = "keep"

	t.Run("free play to a match with a map: the countdown of round 1 on it, players held", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		room.setGameMaster("killer")
		chosen := room.mapOfType(chosenType)
		mustChange(t, room, "killer", func(settings *types.RoomSettings) {
			roundsTo(3)(settings)
			settings.MapRotation = true
			settings.MapType = chosenType
		})
		m := &matchTest{t: t, room: room, clock: clock}
		m.assertPhase(types.MatchPhaseCountdown, 1)
		if got := room.currentMap(); got != chosen {
			t.Fatalf("round 1 is on %q, want %q", got.GetName(), chosen.GetName())
		}
		m.assertPlaced("killer", "victim")
		// Held: a dash in the countdown is dropped
		player := roomPlayer(t, room, "killer")
		x, _ := playerXY(t, player)
		pressKey(room, "killer", "D")
		runTicks(room, clock, 200*time.Millisecond)
		if got, _ := playerXY(t, player); got != x {
			t.Errorf("the killer moved from x %v to %v in the countdown", x, got)
		}
		room.simLock.Lock()
		next := room.nextRoundMap
		room.simLock.Unlock()
		if next != nil {
			t.Errorf("round 2 is held on %q, want rotation to draw it", next.GetName())
		}
		m.playRound(1)
		m.kill("killer", "victim")
		m.endRoundWait()
		if got := room.currentMap(); got == chosen {
			t.Errorf("round 2 is on %q again with rotation on", got.GetName())
		}
	})

	t.Run("a switch to free play that waits with a map puts the map in place at the next round", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		chosen := m.room.mapOfType(chosenType)
		first := m.room.currentMap()
		mustChange(t, m.room, "killer", func(settings *types.RoomSettings) {
			roundsTo(0)(settings)
			settings.MapType = chosenType
		})
		if got := m.room.currentMap(); got != first {
			t.Fatalf("the round of the change is on %q, want %q", got.GetName(), first.GetName())
		}
		m.kill("killer", "victim")
		m.tick(roundOverTime)
		assertFreePlay(t, m.room)
		if got := m.room.currentMap(); got != chosen {
			t.Errorf("free play is on %q, want %q", got.GetName(), chosen.GetName())
		}
		m.assertPlaced("killer", "victim")
	})

	t.Run("a match to free play at once with a map stays on it", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePaused)
		chosen := m.room.mapOfType(chosenType)
		mustChange(t, m.room, "killer", func(settings *types.RoomSettings) {
			roundsTo(0)(settings)
			settings.MapType = chosenType
		})
		assertFreePlay(t, m.room)
		if got := m.room.currentMap(); got != chosen {
			t.Errorf("free play is on %q, want %q", got.GetName(), chosen.GetName())
		}
	})
}

// teamsTo returns an edit of settings that turns teams on or off.
func teamsTo(on bool) func(*types.RoomSettings) {
	return func(settings *types.RoomSettings) { settings.Teams = on }
}

// assertSplit checks that every player of the room is on team 1 or team 2, and that the sizes of
// the teams differ by at most one.
func assertSplit(t *testing.T, room *GameRoom) {
	t.Helper()
	sizes := make(map[int]int)
	for id, team := range teamsOf(room) {
		if team != game_objects.Team1 && team != game_objects.Team2 {
			t.Errorf("%s is on team %d, want team 1 or 2", id, team)
		}
		sizes[team]++
	}
	if diff := sizes[game_objects.Team1] - sizes[game_objects.Team2]; diff < -1 || diff > 1 {
		t.Errorf("the teams have %d and %d players, want sizes that differ by at most one", sizes[game_objects.Team1], sizes[game_objects.Team2])
	}
}

// assertNoTeams checks that no player of the room is on a team.
func assertNoTeams(t *testing.T, room *GameRoom) {
	t.Helper()
	for id, team := range teamsOf(room) {
		if team != game_objects.NoTeam {
			t.Errorf("%s is on team %d, want none", id, team)
		}
	}
}

// partitionOf returns who plays with whom: for each player of the room in the order they joined,
// whether it is on the team of the first, so that two splits that only swap the teams' numbers
// are the same.
func partitionOf(room *GameRoom) string {
	room.simLock.Lock()
	defer room.simLock.Unlock()
	var partition strings.Builder
	players := room.playerObjects()
	for _, player := range players {
		if player.Team() == players[0].Team() {
			partition.WriteByte('=')
		} else {
			partition.WriteByte('x')
		}
	}
	return partition.String()
}

// Turning teams on splits the players at random, with the room's random source, into two teams
// whose sizes differ by at most one, whether the change starts a match or comes in a match room.
func TestChangeSettings_TeamSplit(t *testing.T) {
	t.Parallel()
	ways := []struct {
		name string
		// opts make the room, and turnOn turns its teams on
		opts   []RoomOption
		turnOn func(*types.RoomSettings)
	}{
		{"free play to a match with teams", nil, func(settings *types.RoomSettings) { roundsTo(3)(settings); settings.Teams = true }},
		{"a match room in waiting", []RoomOption{WithRounds(3)}, teamsTo(true)},
	}
	// splitRoom returns a room with players, seeded with seed, whose teams have just been turned on
	splitRoom := func(t *testing.T, opts []RoomOption, turnOn func(*types.RoomSettings), players int, seed int64) *GameRoom {
		t.Helper()
		room, _ := newManualClockRoom(t, nil, append([]RoomOption{WithSeed(seed)}, opts...)...)
		room.setGameMaster("killer")
		if players == 1 {
			room.RemovePlayer("victim")
		}
		for i := 3; i <= players; i++ {
			addPlayer(t, room, fmt.Sprintf("player-%d", i))
		}
		// A spectator is in the room too, and is no player of the split
		if err := room.AddPlayer("spectator", &ConnectedPlayer{ID: "spectator", Name: "spectator", Token: "spectator-token", IsSpectator: true}); err != nil {
			t.Fatalf("adding the spectator: %v", err)
		}
		mustChange(t, room, "killer", turnOn)
		return room
	}

	for _, way := range ways {
		for players := 1; players <= 9; players++ {
			t.Run(fmt.Sprintf("%s with %d players and a spectator is balanced, with the one more on team 1", way.name, players), func(t *testing.T) {
				t.Parallel()
				for seed := range int64(5) {
					room := splitRoom(t, way.opts, way.turnOn, players, seed)
					teams := teamsOf(room)
					if _, ok := teams["spectator"]; ok || len(teams) != players {
						t.Fatalf("the split has %v, want the %d players and no spectator", teams, players)
					}
					assertSplit(t, room)
					team1 := 0
					for _, team := range teams {
						if team == game_objects.Team1 {
							team1++
						}
					}
					if want := (players + 1) / 2; team1 != want {
						t.Errorf("seed %d: team 1 has %d of %d players, want %d", seed, team1, players, want)
					}
				}
			})
		}
	}

	for _, way := range ways {
		t.Run(way.name+": different seeds split the same players differently, and one seed always alike", func(t *testing.T) {
			t.Parallel()
			const players = 6
			partitions := make(map[string]bool)
			for seed := range int64(20) {
				partition := partitionOf(splitRoom(t, way.opts, way.turnOn, players, seed))
				if again := partitionOf(splitRoom(t, way.opts, way.turnOn, players, seed)); again != partition {
					t.Errorf("seed %d split the players as %s and then as %s, want the same split", seed, partition, again)
				}
				partitions[partition] = true
			}
			if len(partitions) < 2 {
				t.Errorf("20 seeds split %d players in %d ways, want at least 2", players, len(partitions))
			}
		})
	}
}

// A change of teams follows the pending rule: at once in free play, waiting and paused, and else at
// the next round, which is round 1 of a new match with all scores 0, as the wins of players and
// those of teams do not convert.
func TestChangeSettings_Teams(t *testing.T) {
	t.Parallel()

	for _, on := range []bool{true, false} {
		for _, phase := range []types.MatchPhase{types.MatchPhaseCountdown, types.MatchPhasePlaying, types.MatchPhaseRoundOver, types.MatchPhaseMatchOver} {
			t.Run(fmt.Sprintf("teams turned on = %v in %s leave the round as it is, and the next is round 1 with all scores 0", on, phase), func(t *testing.T) {
				t.Parallel()
				var opts []RoomOption
				if !on {
					opts = append(opts, WithTeams())
				}
				m := matchInPhase(t, phase, opts...)
				before := teamsOf(m.room)
				mustChange(t, m.room, "killer", teamsTo(on))
				if pending := pendingOf(m.room); pending == nil || pending.Teams != on {
					t.Fatalf("the settings that wait are %+v, want teams %v", pending, on)
				}
				if m.room.match.teams == on || roomSettings(m.room).Teams == on {
					t.Fatalf("the round of the change has teams = %v, want it unchanged", on)
				}
				if got := teamsOf(m.room); !maps.Equal(got, before) {
					t.Fatalf("the round of the change has the teams %v, want %v", got, before)
				}

				// The round ends as it would have without the change: the killer wins it, or its team
				switch phase {
				case types.MatchPhaseCountdown:
					m.playRound(1)
					m.kill("killer", "victim")
				case types.MatchPhasePlaying:
					m.kill("killer", "victim")
				}
				if phase != types.MatchPhaseMatchOver {
					m.assertPhase(types.MatchPhaseRoundOver, 1)
					if on {
						m.assertWins(map[string]int{"killer": 1})
					} else {
						m.assertTeamWins(map[int]int{team1: 1})
					}
				}

				m.endRoundWait()
				m.assertPhase(types.MatchPhaseCountdown, 1)
				m.assertWins(map[string]int{})
				m.assertTeamWins(map[int]int{})
				if on {
					assertSplit(t, m.room)
				} else {
					assertNoTeams(t, m.room)
				}
				if m.room.match.teams != on || roomSettings(m.room).Teams != on || pendingOf(m.room) != nil {
					t.Errorf("the next round has teams = %v with settings %+v and %+v waiting, want teams %v and none waiting",
						m.room.match.teams, roomSettings(m.room), pendingOf(m.room), on)
				}
				for _, score := range m.room.matchInfo().Scores {
					if score.Wins != 0 {
						t.Errorf("%s has %d wins in round 1 of the new match, want 0", score.PlayerID, score.Wins)
					}
				}
			})
		}
	}

	for _, on := range []bool{true, false} {
		for _, phase := range []types.MatchPhase{types.MatchPhaseWaiting, types.MatchPhasePaused} {
			t.Run(fmt.Sprintf("teams turned on = %v in %s are at once, and the match that follows keeps them", on, phase), func(t *testing.T) {
				t.Parallel()
				var opts []RoomOption
				if !on {
					opts = append(opts, WithTeams())
				}
				m := matchInPhase(t, phase, opts...)
				if phase == types.MatchPhasePaused {
					if info := m.room.matchInfo(); info.WinnerID == "" && info.WinnerTeam == game_objects.NoTeam {
						t.Fatalf("the pause has no winner before the change: %+v", info)
					}
				}
				mustChange(t, m.room, "killer", teamsTo(on))
				if pending := pendingOf(m.room); pending != nil {
					t.Errorf("the settings %+v wait, want none", pending)
				}
				// The scores start again, so the pause names no winner and no awards of the match that ended
				if info := m.room.matchInfo(); phase == types.MatchPhasePaused &&
					(info.WinnerID != "" || info.WinnerName != "" || info.WinnerTeam != game_objects.NoTeam || info.Awards != nil) {
					t.Errorf("the pause after the change has winner %q named %q, team %d and awards %v, want none",
						info.WinnerID, info.WinnerName, info.WinnerTeam, info.Awards)
				}
				if m.room.match.teams != on {
					t.Errorf("the match has teams = %v after the change, want %v", m.room.match.teams, on)
				}
				m.assertWins(map[string]int{})
				m.assertTeamWins(map[int]int{})
				split := teamsOf(m.room)
				if on {
					assertSplit(t, m.room)
				} else {
					assertNoTeams(t, m.room)
				}

				if phase == types.MatchPhaseWaiting {
					m.tick(0)
				} else if err := m.room.resumeMatch("killer"); err != nil {
					t.Fatalf("resume: %v", err)
				}
				m.assertPhase(types.MatchPhaseCountdown, 1)
				if got := teamsOf(m.room); !maps.Equal(got, split) {
					t.Errorf("round 1 has the teams %v, want those of the change, %v", got, split)
				}
			})
		}
	}

	t.Run("one change takes free play to a match of two against two", func(t *testing.T) {
		t.Parallel()
		room, clock := newManualClockRoom(t, nil)
		room.setGameMaster("killer")
		addPlayer(t, room, "third")
		addPlayer(t, room, "fourth")
		mustChange(t, room, "killer", func(settings *types.RoomSettings) {
			roundsTo(3)(settings)
			settings.Teams = true
		})
		m := &matchTest{t: t, room: room, clock: clock}
		m.assertPhase(types.MatchPhaseCountdown, 1)
		assertSplit(t, room)
		if !room.match.teams {
			t.Error("the match has no teams")
		}
		update := fullUpdate(room)
		if !update.Settings.Teams || update.Match == nil {
			t.Fatalf("a full update after the change has the settings %+v and match %+v, want teams and a match", update.Settings, update.Match)
		}
		for _, score := range update.Match.Scores {
			if score.Team != game_objects.Team1 && score.Team != game_objects.Team2 {
				t.Errorf("the score of %s has team %d, want team 1 or 2", score.PlayerID, score.Team)
			}
		}
	})

	t.Run("a player that joins after the split goes to the smaller team", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseWaiting)
		m.join("third")
		mustChange(t, m.room, "killer", teamsTo(true))
		sizes := make(map[int]int)
		for _, team := range teamsOf(m.room) {
			sizes[team]++
		}
		smaller := game_objects.Team2
		if sizes[game_objects.Team1] < sizes[game_objects.Team2] {
			smaller = game_objects.Team1
		}
		m.join("fourth")
		if got := teamsOf(m.room)["fourth"]; got != smaller {
			t.Errorf("the player that joined is on team %d, want the smaller team %d of %v", got, smaller, sizes)
		}
		assertSplit(t, m.room)
	})

	t.Run("a teams change at the end of match_over with one player left waits for a second, who starts round 1 with teams", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhaseMatchOver)
		mustChange(t, m.room, "killer", teamsTo(true))
		m.room.RemovePlayer("victim")
		m.endRoundWait()
		m.assertPhase(types.MatchPhaseWaiting, 0)
		m.assertWins(map[string]int{})
		m.assertTeamWins(map[int]int{})
		m.assertTeams(map[string]int{"killer": team1})
		if !m.room.match.teams || pendingOf(m.room) != nil {
			t.Fatalf("waiting has teams = %v with %+v waiting, want teams and nothing waiting", m.room.match.teams, pendingOf(m.room))
		}
		m.join("late")
		m.tick(0)
		m.assertPhase(types.MatchPhaseCountdown, 1)
		m.assertTeams(map[string]int{"killer": team1, "late": team2})
	})

	for _, phase := range []types.MatchPhase{types.MatchPhasePlaying, types.MatchPhaseRoundOver} {
		t.Run(fmt.Sprintf("teams changed with a map and roundsToWin in %s: round 1 of the new match is on the map and counts to the new number", phase), func(t *testing.T) {
			t.Parallel()
			const chosenType = "keep"
			m := matchInPhase(t, phase)
			chosen := m.room.mapOfType(chosenType)
			first := m.room.currentMap()
			if chosen == first {
				t.Fatalf("the room is on %q already", chosen.GetName())
			}
			mustChange(t, m.room, "killer", func(settings *types.RoomSettings) {
				settings.Teams = true
				settings.RoundsToWin = 2
				settings.MapType = chosenType
			})
			if got := m.room.currentMap(); got != first {
				t.Fatalf("the round of the change is on %q, want %q", got.GetName(), first.GetName())
			}
			if phase == types.MatchPhasePlaying {
				m.kill("killer", "victim")
			}
			m.endRoundWait()
			m.assertPhase(types.MatchPhaseCountdown, 1)
			if got := m.room.currentMap(); got != chosen {
				t.Errorf("round 1 of the new match is on %q, want %q", got.GetName(), chosen.GetName())
			}
			if got := m.room.match.roundsToWin; got != 2 {
				t.Errorf("the new match counts to %d, want 2", got)
			}
			assertSplit(t, m.room)
			m.assertTeamWins(map[int]int{})
		})
	}

	t.Run("a change back before the next round cancels the change of teams", func(t *testing.T) {
		t.Parallel()
		m := matchInPhase(t, types.MatchPhasePlaying)
		mustChange(t, m.room, "killer", teamsTo(true))
		mustChange(t, m.room, "killer", teamsTo(false))
		m.kill("killer", "victim")
		m.endRoundWait()
		m.assertPhase(types.MatchPhaseCountdown, 2)
		m.assertWins(map[string]int{"killer": 1})
		assertNoTeams(t, m.room)
	})
}
