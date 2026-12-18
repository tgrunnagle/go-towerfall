package server

import (
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/types"
)

// The dead players of a voteTest, who joined during round 1
var ghosts = []string{"ghost1", "ghost2", "ghost3"}

// voteTest plays round 1 of a match room with item drops of every kind, in which "killer" and
// "victim" live and the ghosts are dead.
type voteTest struct {
	*matchTest
}

func newVoteTest(t *testing.T, opts ...RoomOption) *voteTest {
	t.Helper()
	room, clock := newManualClockRoom(t, nil, append([]RoomOption{WithRounds(3), WithItemDrops()}, opts...)...)
	v := &voteTest{&matchTest{t: t, room: room, clock: clock}}
	v.tick(0)
	v.assertPhase(types.MatchPhaseCountdown, 1)
	for _, id := range ghosts {
		v.join(id)
		v.assertDead(id, true)
	}
	v.playRound(1)
	return v
}

// candidates returns the candidates of the open vote, and fails the test if there is none.
func (v *voteTest) candidates() []string {
	v.t.Helper()
	candidates := v.room.itemDrops.candidates
	if len(candidates) == 0 {
		v.t.Fatal("no vote is open")
	}
	return slices.Clone(candidates)
}

// vote casts a vote that must count.
func (v *voteTest) vote(id, kind string) {
	v.t.Helper()
	if !v.room.castItemVote(id, kind) {
		v.t.Fatalf("the vote of %s for %q does not count", id, kind)
	}
}

// nextItemKind ticks until the next item is due, wait from now, and returns its kind.
func (v *voteTest) nextItemKind(wait time.Duration) string {
	v.t.Helper()
	expectNextItem(v.t, v.room, v.clock, wait)
	return onlyItem(v.t, v.room).Kind()
}

// take lets a living player take the item that lies in the room, which starts the wait for
// the next one.
func (v *voteTest) take() {
	v.t.Helper()
	x, y := itemXY(v.t, onlyItem(v.t, v.room))
	placePlayer(v.room, roomPlayer(v.t, v.room, "killer"), x, y)
	v.tick(testTickInterval)
	if items := roomItems(v.room); len(items) != 0 {
		v.t.Fatal("the item was not taken")
	}
}

// itemVoteOf returns the item vote of an update, or nil.
func itemVoteOf(update *types.GameUpdate) *types.ItemVoteInfo {
	if update == nil || update.Match == nil {
		return nil
	}
	return update.Match.ItemVote
}

func TestItemVote_MostVotesDrop(t *testing.T) {
	t.Parallel()
	for name, votes := range map[string][]int{
		"one vote":           {1},
		"two against one":    {2, 0, 2},
		"the third, by two":  {2, 2},
		"all for the first":  {0, 0, 0},
		"one each, but two":  {1, 1, 0},
		"first and last one": {0, 2, 2},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			v := newVoteTest(t)
			candidates := v.candidates()
			if len(candidates) != 3 {
				t.Fatalf("candidates %v, want 3", candidates)
			}
			counts := make(map[int]int)
			for i, at := range votes {
				v.vote(ghosts[i], candidates[at])
				counts[at]++
			}
			want := votes[0]
			for at, count := range counts {
				if count > counts[want] {
					want = at
				}
			}

			// Everyone is told the vote, and when the item is due
			update := tickUpdate(t, v.room, v.clock)
			wantEndMs := v.clock.Now().Add(-testTickInterval).Add(10 * time.Second).UnixMilli()
			if got := itemVoteOf(update); got == nil || !slices.Equal(got.Kinds, candidates) || got.EndMs != wantEndMs {
				t.Errorf("the update has item vote %+v, want kinds %v ending at %d", got, candidates, wantEndMs)
			}

			// At the time it would be due without votes
			if got := v.nextItemKind(10*time.Second - testTickInterval); got != candidates[want] {
				t.Errorf("a %q dropped, want the %q with the most votes", got, candidates[want])
			}
		})
	}
}

func TestItemVote_TieAndNoVotes(t *testing.T) {
	t.Parallel()
	kinds := listedKinds()
	if len(kinds) < 4 {
		t.Fatalf("only %d kinds, want at least 4 for a vote among 3", len(kinds))
	}

	t.Run("a tie draws among the leaders", func(t *testing.T) {
		t.Parallel()
		random := newLockedRand(1)
		d := &itemDrops{kinds: kinds}
		counts := make(map[string]int)
		for range 200 {
			d.candidates = []string{"x", "y", "z"}
			d.votes = map[string]string{"a": "x", "b": "z", "c": "z", "d": "x"}
			counts[d.nextKind(random)]++
			if d.candidates != nil || d.votes != nil {
				t.Fatal("the vote is still open after the drop")
			}
		}
		if counts["y"] != 0 || counts["x"] < 60 || counts["z"] < 60 {
			t.Errorf("a tie of x and z dropped %v in 200 drops, want both about equally often and nothing else", counts)
		}
	})

	t.Run("without votes any candidate drops, every kind appears and none follows itself", func(t *testing.T) {
		t.Parallel()
		random := newLockedRand(1)
		d := &itemDrops{kinds: kinds}
		dropped := make(map[string]int)
		place := make(map[int]int) // how often the candidate at each place dropped
		last := ""
		for range 200 {
			d.openVote(random)
			candidates := slices.Clone(d.candidates)
			if len(candidates) != 3 || slices.Contains(candidates, last) || len(slices.Compact(slices.Sorted(slices.Values(candidates)))) != 3 {
				t.Fatalf("candidates %v after a %q, want 3 different kinds and not the last one", candidates, last)
			}
			kind := d.nextKind(random)
			at := slices.Index(candidates, kind)
			if at < 0 {
				t.Fatalf("a %q dropped, want one of the candidates %v", kind, candidates)
			}
			place[at]++
			dropped[kind]++
			last = kind
		}
		for _, kind := range kinds {
			if dropped[kind] == 0 {
				t.Errorf("no %q dropped in 200 drops", kind)
			}
		}
		for at := range 3 {
			if place[at] < 40 {
				t.Errorf("the candidate at place %d dropped %d times of 200, want each place about a third", at, place[at])
			}
		}
	})

	t.Run("in a room, a tie drops one of the leaders", func(t *testing.T) {
		t.Parallel()
		for range 5 {
			v := newVoteTest(t)
			candidates := v.candidates()
			v.vote("ghost1", candidates[0])
			v.vote("ghost2", candidates[2])
			if got := v.nextItemKind(10 * time.Second); got != candidates[0] && got != candidates[2] {
				t.Errorf("a %q dropped, want %q or %q", got, candidates[0], candidates[2])
			}
		}
	})
}

func TestItemVote_Refused(t *testing.T) {
	t.Parallel()

	t.Run("in the room", func(t *testing.T) {
		t.Parallel()
		v := newVoteTest(t)
		if err := v.room.AddPlayer("watcher", &ConnectedPlayer{ID: "watcher", Name: "watcher", Token: "watcher-token", IsSpectator: true}); err != nil {
			t.Fatal(err)
		}
		if err := v.room.AddPlayer("bot", &ConnectedPlayer{ID: "bot", Name: "bot", Token: "bot-token", IsBot: true}); err != nil {
			t.Fatal(err)
		}
		v.assertDead("bot", true)
		candidates := v.candidates()
		v.vote("ghost1", candidates[1])
		notCandidate := ""
		for _, kind := range listedKinds() {
			if !slices.Contains(candidates, kind) {
				notCandidate = kind
				break
			}
		}

		for _, tt := range []struct{ name, id, kind string }{
			{name: "a living player", id: "killer", kind: candidates[0]},
			{name: "a spectator", id: "watcher", kind: candidates[0]},
			{name: "a bot", id: "bot", kind: candidates[0]},
			{name: "a player that is not in the room", id: "stranger", kind: candidates[0]},
			{name: "a kind that is no candidate", id: "ghost2", kind: notCandidate},
			{name: "a kind that does not exist", id: "ghost2", kind: "teapot"},
			{name: "no kind", id: "ghost2", kind: ""},
		} {
			if v.room.castItemVote(tt.id, tt.kind) {
				t.Errorf("the vote of %s counts", tt.name)
			}
		}
		if want := map[string]string{"ghost1": candidates[1]}; !maps.Equal(v.room.itemDrops.votes, want) {
			t.Errorf("votes %v, want %v", v.room.itemDrops.votes, want)
		}
		if got := v.nextItemKind(10 * time.Second); got != candidates[1] {
			t.Errorf("a %q dropped, want the %q of the one vote that counts", got, candidates[1])
		}
	})

	t.Run("of a player that left", func(t *testing.T) {
		t.Parallel()
		v := newVoteTest(t)
		candidates := v.candidates()
		v.vote("ghost1", candidates[0])
		v.vote("ghost2", candidates[0])
		v.vote("ghost3", candidates[2])
		v.room.RemovePlayer("ghost1")
		v.room.RemovePlayer("ghost2")
		if got := v.nextItemKind(10 * time.Second); got != candidates[2] {
			t.Errorf("a %q dropped, want the %q of the one player that is still there", got, candidates[2])
		}
	})

	t.Run("outside playing", func(t *testing.T) {
		t.Parallel()
		v := newVoteTest(t)
		candidates := v.candidates()
		v.kill("killer", "victim")
		v.assertPhase(types.MatchPhaseRoundOver, 1)
		if v.room.castItemVote("ghost1", candidates[0]) {
			t.Error("a vote counts in round_over")
		}
		if got := itemVoteOf(tickUpdate(t, v.room, v.clock)); got != nil {
			t.Errorf("an update in round_over has item vote %+v", got)
		}

		// A player that joins in the countdown of round 2 is dead until round 3
		runTicks(v.room, v.clock, roundOverTime)
		v.assertPhase(types.MatchPhaseCountdown, 2)
		v.join("late")
		v.assertDead("late", true)
		candidates = v.candidates()
		if v.room.castItemVote("late", candidates[0]) {
			t.Error("a vote counts in the countdown")
		}
		if got := itemVoteOf(tickUpdate(t, v.room, v.clock)); got != nil {
			t.Errorf("an update in the countdown has item vote %+v", got)
		}
		runTicks(v.room, v.clock, roundCountdown)
		v.assertPhase(types.MatchPhasePlaying, 2)
		v.vote("late", candidates[0])
	})

	t.Run("in a malformed message", func(t *testing.T) {
		t.Parallel()
		v := newVoteTest(t)
		s := NewServer()
		s.roomManager.AddGameRoom(v.room) // no tick loop: the test ticks it
		httpServer := httptest.NewServer(http.HandlerFunc(s.HandleWebSocket))
		t.Cleanup(httpServer.Close)
		player, _ := v.room.GetPlayer("ghost1")
		client := connectPlayer(t, httpServer.URL, v.room, player)
		candidates := v.candidates()
		// The messages of a connection are handled in order, so the rejoin that follows them
		// is answered once they are
		voted := func() string {
			client.rejoin(v.room, player)
			v.room.simLock.Lock()
			defer v.room.simLock.Unlock()
			return v.room.itemDrops.votes["ghost1"]
		}

		client.send("ItemVote", types.ItemVoteRequest{Kind: candidates[0]})
		if got := voted(); got != candidates[0] {
			t.Fatalf("the vote is %q, want the %q sent", got, candidates[0])
		}
		for _, payload := range []string{
			`{"kind": 2}`,
			`{"kind": ["` + candidates[1] + `"]}`,
			`"` + candidates[1] + `"`,
			`[]`,
		} {
			if err := client.ws.WriteJSON(types.Message{Type: "ItemVote", Payload: json.RawMessage(payload)}); err != nil {
				t.Fatal(err)
			}
		}
		if got := voted(); got != candidates[0] {
			t.Errorf("the vote is %q after the malformed messages, want %q", got, candidates[0])
		}
	})
}

func TestItemVote_Replaced(t *testing.T) {
	t.Parallel()
	v := newVoteTest(t)
	candidates := v.candidates()
	v.vote("ghost1", candidates[0])
	v.vote("ghost1", candidates[1])
	v.vote("ghost2", candidates[1])
	v.vote("ghost3", candidates[0])
	if got := v.nextItemKind(10 * time.Second); got != candidates[1] {
		t.Errorf("a %q dropped, want the %q that the replaced vote made the leader", got, candidates[1])
	}

	// The next item starts without votes, and with candidates of its own
	v.take()
	next := v.candidates()
	if slices.Contains(next, candidates[1]) {
		t.Errorf("candidates %v after a %q, want it left out", next, candidates[1])
	}
	if len(v.room.itemDrops.votes) != 0 {
		t.Errorf("votes %v on the next item, want none", v.room.itemDrops.votes)
	}
	if got := itemVoteOf(tickUpdate(t, v.room, v.clock)); got == nil || !slices.Equal(got.Kinds, next) {
		t.Errorf("the update has item vote %+v, want the kinds %v", got, next)
	}
}

func TestItemVote_NoneOnceLavaIsNear(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		suddenDeath bool
		takenAt     time.Duration // after playing began
		wantVote    bool
	}{
		"sudden death, the next item due before the lava":    {suddenDeath: true, takenAt: 29 * time.Second, wantVote: true},
		"sudden death, the next item due after the lava":     {suddenDeath: true, takenAt: 31 * time.Second},
		"sudden death, the next item due as the lava begins": {suddenDeath: true, takenAt: 30 * time.Second},
		"no sudden death, the next item due after 40 s":      {takenAt: 31 * time.Second, wantVote: true},
		"no sudden death, the next item due after the round": {takenAt: 51 * time.Second},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			var opts []RoomOption
			if tt.suddenDeath {
				opts = append(opts, WithSuddenDeath())
			}
			v := newVoteTest(t, opts...)
			playingAt := v.clock.Now()
			// Away from the spawn locations, where the item drops, until one of them takes it
			for _, id := range []string{"killer", "victim"} {
				placePlayer(v.room, roomPlayer(t, v.room, id), openX, openY)
			}
			v.nextItemKind(10 * time.Second)
			runTicks(v.room, v.clock, tt.takenAt-v.clock.Now().Sub(playingAt)-testTickInterval)
			v.take()

			var withVote int
			for v.clock.Now().Sub(playingAt) < lavaStart+testTickInterval {
				vote := itemVoteOf(tickUpdate(t, v.room, v.clock))
				if vote == nil {
					continue
				}
				withVote++
				if wantEndMs := v.room.itemDrops.nextAt.UnixMilli(); vote.EndMs != wantEndMs {
					t.Fatalf("the vote ends at %d, want %d", vote.EndMs, wantEndMs)
				}
			}
			if gotVote := withVote > 0; gotVote != tt.wantVote {
				t.Errorf("%d updates have an item vote, want some: %v", withVote, tt.wantVote)
			}
		})
	}
}

func TestItemVote_NoVote(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		opts []RoomOption
		// gap is the time from one drop to the next while each is taken at once, or 0 where
		// rounds end and start in between
		gap time.Duration
	}{
		"match room with one kind": {opts: []RoomOption{WithRounds(3), WithItemDrops(constants.ItemKindBomb)}},
		"free play":                {opts: []RoomOption{WithItemDrops()}, gap: 10*time.Second + testTickInterval},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil, append(tt.opts, WithSeed(1))...)
			oneKind := len(room.itemDrops.kinds) == 1
			var kinds []string
			var droppedAt []time.Time
			for range int((5 * time.Minute) / testTickInterval) {
				update := tickUpdate(t, room, clock)
				if got := itemVoteOf(update); got != nil || room.itemDrops.candidates != nil {
					t.Fatalf("the update has item vote %+v with candidates %v, want none", got, room.itemDrops.candidates)
				}
				items := roomItems(room)
				if len(items) == 0 {
					continue
				}
				kinds = append(kinds, items[0].Kind())
				droppedAt = append(droppedAt, clock.Now())
				items[0].SetState(constants.StateDestroyed, true)
				room.removeObject(items[0])
			}

			if len(kinds) < 20 {
				t.Fatalf("%d items dropped in 5 minutes, want at least 20", len(kinds))
			}
			for i, kind := range kinds {
				if oneKind && kind != constants.ItemKindBomb {
					t.Errorf("a %q dropped in a room of bombs", kind)
				}
				if !oneKind && i > 0 && kind == kinds[i-1] {
					t.Errorf("a %q dropped twice in a row", kind)
				}
				if tt.gap > 0 && i > 0 && droppedAt[i].Sub(droppedAt[i-1]) != tt.gap {
					t.Errorf("drop %d came %v after the one before, want %v", i, droppedAt[i].Sub(droppedAt[i-1]), tt.gap)
				}
			}
		})
	}
}
