package server

import (
	"maps"
	"slices"
	"testing"
	"time"

	"go-ws-server/pkg/server/simclock"
)

// testDirectory returns a room directory with a clock that stands still, and the clock.
func testDirectory() (*roomDirectory, *simclock.ManualClock) {
	clock := simclock.NewManualClock()
	d := newRoomDirectory()
	d.now = clock.Now
	return d, clock
}

// owners returns the owner's address of each room in the directory, by the room's ID and code.
func (d *roomDirectory) owners() map[roomEntry]string {
	owners := make(map[roomEntry]string)
	for _, list := range d.learned() {
		for _, room := range list.Rooms {
			owners[room] = list.Address
		}
	}
	return owners
}

// checkOwners checks which rooms the directory has, and with which owners.
func (d *roomDirectory) checkOwners(t *testing.T, want map[roomEntry]string) {
	t.Helper()
	if got := d.owners(); !maps.Equal(got, want) {
		t.Errorf("the directory has %v, want %v", got, want)
	}
}

// answer returns what the directory's server, which has the rooms own, answers a peer.
func (d *roomDirectory) answer(version int64, own ...roomEntry) roomDirectoryAnswer {
	return roomDirectoryAnswer{Own: roomList{Server: d.server, Version: version, Rooms: own}, Learned: d.learned()}
}

func TestRoomDirectory_Merge_RejectsInvalidLists(t *testing.T) {
	t.Parallel()
	const asked, third = "192.0.2.1:4000", "192.0.2.2:4000"
	d, clock := testDirectory()
	own, valid, tested := roomEntry{"own", "OWN1"}, roomEntry{"valid", "VAL1"}, roomEntry{"tested", "TEST"}

	tests := []struct {
		name    string
		address string
		server  string
		ageMs   int64
		want    bool
	}{
		{"valid", third, "third", 1800, true},
		{"made now", third, "third", 0, true},
		{"30 s old", third, "third", 30_000, true},
		{"older than 30 s", third, "third", 30_001, false},
		{"age that overflows a duration", third, "third", 1 << 62, false},
		{"negative age", third, "third", -1, false},
		{"address that was not resolved", "192.0.2.9:4000", "third", 1800, false},
		{"no address", "", "third", 1800, false},
		{"the address that was asked", asked, "third", 1800, false},
		{"the pod itself", third, d.server, 1800, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clear(d.lists)
			clear(d.ownAddresses)
			const other = "192.0.2.3:4000"
			answer := roomDirectoryAnswer{
				Own: roomList{Server: "asked", Version: 1, Rooms: []roomEntry{own}},
				Learned: []learnedRoomList{
					{roomList: roomList{Server: tt.server, Version: 9, Rooms: []roomEntry{tested}}, Address: tt.address, AgeMs: tt.ageMs},
					{roomList: roomList{Server: "other", Version: 9, Rooms: []roomEntry{valid}}, Address: other, AgeMs: 5},
				},
			}
			if d.merge(asked, answer, clock.Now(), []string{asked, third, other}) {
				t.Error("the pod takes the peer for itself")
			}
			want := map[roomEntry]string{own: asked, valid: other}
			if tt.want {
				want[tested] = tt.address
			}
			d.checkOwners(t, want)
		})
	}
}

// A pod that restarted at its address does not take the rooms that it had before for a peer's.
func TestRoomDirectory_Merge_OwnAddress(t *testing.T) {
	t.Parallel()
	const own, peer = "192.0.2.1:4000", "192.0.2.2:4000"
	d, clock := testDirectory()
	before := learnedRoomList{roomList: roomList{Server: "before", Version: 1, Rooms: []roomEntry{{"old", "OLD1"}}}, Address: own}
	answer := roomDirectoryAnswer{Own: roomList{Server: "peer", Version: 1}, Learned: []learnedRoomList{before}}

	d.merge(peer, answer, clock.Now(), []string{own, peer})
	if !d.merge(own, d.answer(1), clock.Now(), []string{own, peer}) {
		t.Error("the pod does not take itself for itself")
	}
	d.checkOwners(t, map[roomEntry]string{})
	d.merge(peer, answer, clock.Now(), []string{own, peer})
	d.checkOwners(t, map[roomEntry]string{})
}

func TestRoomDirectory_Merge_OldListIgnored(t *testing.T) {
	t.Parallel()
	const owner, first, second = "192.0.2.1:4000", "192.0.2.2:4000", "192.0.2.3:4000"
	peers := []string{owner, first, second}
	open, closed := roomEntry{"open", "OPEN"}, roomEntry{"closed", "SHUT"}
	old := roomDirectoryAnswer{Own: roomList{Server: "owner", Version: 7, Rooms: []roomEntry{open, closed}}}
	newer := roomDirectoryAnswer{Own: roomList{Server: "owner", Version: 8, Rooms: []roomEntry{open}}}
	want := map[roomEntry]string{open: owner}

	t.Run("two pods pass their lists to each other", func(t *testing.T) {
		t.Parallel()
		a, clock := testDirectory()
		b, _ := testDirectory()
		b.now = clock.Now
		a.merge(owner, old, clock.Now(), peers)
		b.merge(owner, newer, clock.Now(), peers)
		for range 3 {
			clock.Advance(time.Second)
			// Both answers are made before either arrives
			fromA, fromB := a.answer(1), b.answer(1)
			b.merge(first, fromA, clock.Now(), peers)
			a.merge(second, fromB, clock.Now(), peers)
			delete(a.lists, second)
			delete(b.lists, first)
			a.checkOwners(t, want)
			b.checkOwners(t, want)
		}
	})

	t.Run("the closed room was forgotten", func(t *testing.T) {
		t.Parallel()
		d, clock := testDirectory()
		d.merge(owner, old, clock.Now(), peers)
		passedOn := d.learned()
		d.forget(owner, closed.ID)
		d.checkOwners(t, want)
		d.merge(first, roomDirectoryAnswer{Own: roomList{Server: "first"}, Learned: passedOn}, clock.Now(), peers)
		d.checkOwners(t, want)
		if !slices.Contains(passedOn[0].Rooms, closed) {
			t.Error("forgetting the room changed a list that was passed on")
		}
	})

	t.Run("the owner itself has a lower version", func(t *testing.T) {
		t.Parallel()
		d, clock := testDirectory()
		d.merge(owner, newer, clock.Now(), peers)
		restarted, room := newer, roomEntry{"new", "NEW1"}
		restarted.Own = roomList{Server: "restarted", Version: 1, Rooms: []roomEntry{room}}
		d.merge(owner, restarted, clock.Now(), peers)
		d.checkOwners(t, map[roomEntry]string{room: owner})
	})
}

func TestRoomDirectory_Expiry(t *testing.T) {
	t.Parallel()
	addresses := []string{"192.0.2.1:4000", "192.0.2.2:4000", "192.0.2.3:4000", "192.0.2.4:4000"}
	owner := addresses[0]
	room := roomEntry{"room", "ROOM"}

	// The list goes from pod to pod, whose clocks differ, each 7.0001 s after the one before
	const between = 7*time.Second + 100*time.Microsecond
	var pods []*roomDirectory
	var clocks []*simclock.ManualClock
	advance := func(by time.Duration) {
		for _, clock := range clocks {
			clock.Advance(by)
		}
	}
	for i := range 3 {
		d, clock := testDirectory()
		clock.Advance(time.Duration(i) * time.Hour)
		pods, clocks = append(pods, d), append(clocks, clock)
	}
	pods[0].merge(owner, roomDirectoryAnswer{Own: roomList{Server: "owner", Version: 1, Rooms: []roomEntry{room}}}, clocks[0].Now(), addresses)
	for i := 1; i < len(pods); i++ {
		advance(between)
		pods[i].merge(addresses[i], pods[i-1].answer(1), clocks[i].Now(), addresses)
	}

	usedBy := func() (users int) {
		for _, pod := range pods {
			_, _, foundByID := pod.find(roomKeyID, room.ID)
			_, _, foundByCode := pod.find(roomKeyCode, room.Code)
			_, passedOn := pod.owners()[room]
			if foundByID != foundByCode || foundByID != passedOn {
				t.Errorf("found by ID: %v, by code: %v, passed on: %v, want all the same", foundByID, foundByCode, passedOn)
			}
			if foundByID {
				users++
			}
		}
		return users
	}
	// Each pod may take the list for up to a millisecond too old, as an age has whole milliseconds
	advance(maxRoomListAge - 2*between - 2*time.Millisecond)
	if n := usedBy(); n != len(pods) {
		t.Errorf("%d pods use the list shortly before it is 30 s old, want %d", n, len(pods))
	}
	advance(2*time.Millisecond + 1)
	if n := usedBy(); n != 0 {
		t.Errorf("%d pods use the list after 30 s, want none", n)
	}
}

func TestRoomDirectory_Find(t *testing.T) {
	t.Parallel()
	const older, newer = "192.0.2.1:4000", "192.0.2.2:4000"
	d, clock := testDirectory()
	peers := []string{older, newer}
	d.merge(older, roomDirectoryAnswer{Own: roomList{Server: "older", Version: 1, Rooms: []roomEntry{{"a", "AAAA"}, {"b", "SAME"}}}}, clock.Now(), peers)
	clock.Advance(time.Second)
	d.merge(newer, roomDirectoryAnswer{Own: roomList{Server: "newer", Version: 1, Rooms: []roomEntry{{"c", "SAME"}}}}, clock.Now(), peers)

	tests := []struct {
		name            string
		key             roomKey
		value           string
		address, roomID string
	}{
		{"ID", roomKeyID, "a", older, "a"},
		{"code", roomKeyCode, "AAAA", older, "a"},
		{"code in lower case", roomKeyCode, "aaaa", older, "a"},
		{"code of two rooms", roomKeyCode, "SAME", newer, "c"},
		{"code as an ID", roomKeyID, "AAAA", "", ""},
		{"unknown", roomKeyID, "none", "", ""},
		{"empty", roomKeyCode, "", "", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			address, roomID, found := d.find(tt.key, tt.value)
			if address != tt.address || roomID != tt.roomID || found != (tt.address != "") {
				t.Errorf("found %q at %q (%v), want %q at %q", roomID, address, found, tt.roomID, tt.address)
			}
		})
	}
}
