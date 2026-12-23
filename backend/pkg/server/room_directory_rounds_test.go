package server

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// roundWith runs one round in which the server tries the peer other first.
func (p *peerPod) roundWith(t *testing.T, other *peerPod) {
	t.Helper()
	p.peers.shuffle = func(addresses []string) {
		if i := slices.Index(addresses, other.address); i > 0 {
			addresses[0], addresses[i] = addresses[i], addresses[0]
		}
	}
	if err := p.peers.directoryRound(t.Context()); err != nil {
		t.Fatalf("the round failed: %v", err)
	}
}

// entry returns how the room directory names a room.
func entry(room *GameRoom) roomEntry { return roomEntry{ID: room.ID, Code: room.RoomCode} }

func TestRoomDirectory_Round_LearnsPeersRooms(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 3)
	asking, asked, third := pods[0], pods[1], pods[2]
	first, _ := asked.addRoom(t)
	second, _ := asked.addRoom(t)
	third.addRoom(t)
	asked.roundWith(t, third)
	askedLists, askedOwn := maps.Clone(asked.peers.directory.lists), maps.Clone(asked.peers.directory.ownAddresses)
	asking.addRoom(t)

	asking.roundWith(t, asked)
	got := asking.peers.directory.owners()
	for _, room := range []*GameRoom{first, second} {
		if got[entry(room)] != asked.address {
			t.Errorf("the owner of %v is %q, want %q", entry(room), got[entry(room)], asked.address)
		}
	}
	if len(got) != 3 {
		t.Errorf("the directory has %v, want the two rooms of the peer and the one it learned", got)
	}

	sameList := func(a, b heldRoomList) bool {
		return a.Server == b.Server && a.Version == b.Version && a.madeAt.Equal(b.madeAt) && slices.Equal(a.Rooms, b.Rooms)
	}
	if d := asked.peers.directory; !maps.EqualFunc(d.lists, askedLists, sameList) || !maps.Equal(d.ownAddresses, askedOwn) {
		t.Errorf("being asked changed the directory from %v to %v", askedLists, d.lists)
	}
}

func TestRoomDirectory_Round_LearnsThroughAnotherPod(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 3)
	room, _ := pods[2].addRoom(t)
	pods[1].roundWith(t, pods[2])
	pods[0].roundWith(t, pods[1])
	pods[0].peers.directory.checkOwners(t, map[roomEntry]string{entry(room): pods[2].address})
	if n := pods[2].directoryRequests.Load(); n != 1 {
		t.Errorf("the owner was asked %d times, want once, by the pod in between", n)
	}
}

func TestRoomDirectory_Round_SkipsItself(t *testing.T) {
	t.Parallel()

	t.Run("a peer passes its own list back", func(t *testing.T) {
		t.Parallel()
		pods := startPeers(t, 2)
		pods[0].addRoom(t)
		room, _ := pods[1].addRoom(t)
		pods[1].roundWith(t, pods[0])
		pods[0].roundWith(t, pods[1])
		pods[0].peers.directory.checkOwners(t, map[roomEntry]string{entry(room): pods[1].address})
	})

	t.Run("it tries itself first", func(t *testing.T) {
		t.Parallel()
		pods := startPeers(t, 2)
		pods[0].addRoom(t)
		room, _ := pods[1].addRoom(t)
		for range 3 {
			pods[0].roundWith(t, pods[0])
			pods[0].peers.directory.checkOwners(t, map[roomEntry]string{entry(room): pods[1].address})
		}
		if self, other := pods[0].directoryRequests.Load(), pods[1].directoryRequests.Load(); self != 1 || other != 3 {
			t.Errorf("it asked itself %d times and the other pod %d times, want 1 and 3", self, other)
		}
	})

	t.Run("it is the only peer", func(t *testing.T) {
		t.Parallel()
		pod := startPeers(t, 1)[0]
		pod.addRoom(t)
		for range 10 {
			pod.roundWith(t, pod)
		}
		if n := pod.directoryRequests.Load(); n != 1 {
			t.Errorf("it asked itself %d times, want once", n)
		}
		pod.peers.directory.checkOwners(t, map[roomEntry]string{})
	})
}

// Not parallel: it reads the log output.
func TestRoomDirectory_Round_PeerFails(t *testing.T) {
	answer := func(body string) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, body) }
	}
	directoryWith := func(room roomEntry) http.HandlerFunc {
		body, err := json.Marshal(roomDirectoryAnswer{Own: roomList{Server: "peer", Version: 1, Rooms: []roomEntry{room}}})
		if err != nil {
			t.Fatal(err)
		}
		return answer(string(body))
	}
	before, unwanted, after := roomEntry{"before", "BEFO"}, roomEntry{"unwanted", "UNWA"}, roomEntry{"after", "AFTR"}

	tests := []struct {
		name string
		// fail answers the round. A nil fail means that the peer refuses the connection
		fail http.HandlerFunc
		// rounds is how many rounds fail: fewer than ten where each takes 2 s
		rounds int
	}{
		{"refuses", nil, 10},
		{"hangs", hang, 1},
		{"hangs in the answer", func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.WriteString(w, `{"own": `)
			_ = http.NewResponseController(w).Flush()
			hang(w, r)
		}, 1},
		{"answers with an error", func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			directoryWith(unwanted)(w, nil)
		}, 10},
		{"answers with malformed JSON", answer(`{"own": {"server": "peer", "version": 2, "rooms": [{"id": "unwanted"`), 10},
		{"answers with other JSON", answer(`{}`), 10},
		{"answers with more than 1 MiB", func(w http.ResponseWriter, _ *http.Request) {
			directoryWith(unwanted)(w, nil)
			_, _ = io.WriteString(w, strings.Repeat(" ", maxRoomDirectoryBytes))
		}, 10},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var handler atomic.Value
			handler.Store(directoryWith(before))
			address, _ := fakePeer(t, func(w http.ResponseWriter, r *http.Request) { handler.Load().(http.HandlerFunc)(w, r) })
			pod := startPeers(t, 1)[0]
			pod.peers.resolve = resolvesTo(address)
			pod.peers.runDirectoryRound(t.Context())

			var mu sync.Mutex
			var output bytes.Buffer
			previous := log.Writer()
			log.SetOutput(&lockedWriter{mu: &mu, w: &output})
			defer log.SetOutput(previous)

			if tt.fail == nil {
				pod.peers.directoryAddress = func(string) string { return refusingAddress }
			} else {
				handler.Store(tt.fail)
			}
			for i := range tt.rounds {
				start := time.Now()
				pod.peers.runDirectoryRound(t.Context())
				if elapsed := time.Since(start); elapsed > directoryRoundTimeout+500*time.Millisecond {
					t.Errorf("the round took %v, want at most %v", elapsed, directoryRoundTimeout)
				}
				if pod.peers.failedRounds != i+1 {
					t.Fatalf("%d rounds failed, want %d", pod.peers.failedRounds, i+1)
				}
			}
			pod.peers.directory.checkOwners(t, map[roomEntry]string{before: address})

			handler.Store(directoryWith(after))
			pod.peers.directoryAddress = func(address string) string { return address }
			pod.peers.runDirectoryRound(t.Context())
			pod.peers.directory.checkOwners(t, map[roomEntry]string{after: address})

			mu.Lock()
			defer mu.Unlock()
			var lines []string
			for line := range strings.Lines(output.String()) {
				if strings.Contains(line, "room directory") {
					lines = append(lines, line)
				}
			}
			switch {
			case tt.rounds < failedRoundsLogged && len(lines) > 0:
				t.Errorf("the log has %q, want nothing after %d failed rounds", lines, tt.rounds)
			case tt.rounds >= failedRoundsLogged && (len(lines) != 2 || !strings.Contains(lines[0], "5 rounds in a row") || !strings.Contains(lines[1], "again")):
				t.Errorf("the log has %q, want one line that the rounds fail and one that they work again", lines)
			}
		})
	}
}

func TestRoomDirectory_Routes(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	pod := pods[0]
	room, player := pod.addRoom(t)
	other, _ := pods[1].addRoom(t)
	pod.roundWith(t, pods[1])
	public, internal := http.NewServeMux(), http.NewServeMux()
	pod.RegisterRoutes(public)
	pod.RegisterInternalRoutes(internal)

	tests := []struct {
		name   string
		mux    *http.ServeMux
		method string
		path   string
		status int
	}{
		{"directory on the public port", public, http.MethodGet, "/internal/roomDirectory", http.StatusNotFound},
		{"directory", internal, http.MethodGet, "/internal/roomDirectory", http.StatusOK},
		{"wrong method", internal, http.MethodPost, "/internal/roomDirectory", http.StatusMethodNotAllowed},
		{"lookup on the internal port", internal, http.MethodGet, "/internal/rooms?id=" + room.ID, http.StatusNotFound},
		{"root on the internal port", internal, http.MethodGet, "/", http.StatusNotFound},
		{"health on the internal port", internal, http.MethodGet, "/health", http.StatusNotFound},
		{"maps on the internal port", internal, http.MethodGet, "/api/maps", http.StatusNotFound},
		{"state on the internal port", internal, http.MethodGet, "/api/rooms/" + room.ID + "/state", http.StatusNotFound},
		{"WebSocket on the internal port", internal, http.MethodGet, "/ws", http.StatusNotFound},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			tt.mux.ServeHTTP(recorder, httptest.NewRequest(tt.method, tt.path, nil))
			if recorder.Code != tt.status {
				t.Fatalf("status = %d, want %d", recorder.Code, tt.status)
			}
			if tt.status != http.StatusOK {
				return
			}
			// The exact fields, so that one more would show
			type list struct {
				Server  *string           `json:"server"`
				Version *int64            `json:"version"`
				Address string            `json:"address"`
				AgeMs   *int64            `json:"ageMs"`
				Rooms   []json.RawMessage `json:"rooms"`
			}
			var answer struct {
				Own     list   `json:"own"`
				Learned []list `json:"learned"`
			}
			body := recorder.Body.String()
			decoder := json.NewDecoder(strings.NewReader(body))
			decoder.DisallowUnknownFields()
			if err := decoder.Decode(&answer); err != nil {
				t.Fatalf("decode %s: %v", body, err)
			}
			if len(answer.Learned) != 1 || answer.Learned[0].Address != pods[1].address || answer.Learned[0].AgeMs == nil {
				t.Fatalf("the answer is %s, want one learned list, of %s", body, pods[1].address)
			}
			for want, lists := range map[*GameRoom]list{room: answer.Own, other: answer.Learned[0]} {
				entry := `{"id":"` + want.ID + `","code":"` + want.RoomCode + `"}`
				if lists.Server == nil || lists.Version == nil || len(lists.Rooms) != 1 || string(lists.Rooms[0]) != entry {
					t.Errorf("the answer is %s, want a server, a version and the room %s", body, entry)
				}
			}
			for name, secret := range map[string]string{"password": `"` + room.Password + `"`, "player token": player.Token, "player": player.ID} {
				if strings.Contains(body, secret) {
					t.Errorf("the answer has the %s: %s", name, body)
				}
			}
		})
	}
}

// An empty directory is empty lists, not null.
func TestRoomDirectory_Answer_NoRooms(t *testing.T) {
	t.Parallel()
	pod := startPeers(t, 1)[0]
	var versions []int64
	for range 2 {
		recorder := httptest.NewRecorder()
		pod.handleRoomDirectory(recorder, nil)
		if body := recorder.Body.String(); !strings.Contains(body, `"rooms":[]`) || !strings.Contains(body, `"learned":[]`) {
			t.Errorf("the answer is %s, want empty lists", body)
		}
		var answer roomDirectoryAnswer
		if err := json.Unmarshal(recorder.Body.Bytes(), &answer); err != nil {
			t.Fatal(err)
		}
		versions = append(versions, answer.Own.Version)
	}
	if versions[1] <= versions[0] {
		t.Errorf("the versions are %v, want them to rise", versions)
	}
	if startedAfter := time.Now().Add(-time.Minute).UnixNano(); versions[0] < startedAfter {
		t.Errorf("the first version is %d, want it to start at the time the server started", versions[0])
	}
}

func TestRoomDirectory_ClosedRoom_Removed(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 3)
	owner, direct, indirect := pods[0], pods[1], pods[2]
	open, _ := owner.addRoom(t)
	closed, _ := owner.addRoom(t)
	both := map[roomEntry]string{entry(open): owner.address, entry(closed): owner.address}
	for _, pod := range []*peerPod{direct, indirect} {
		pod.roundWith(t, owner)
		pod.peers.directory.checkOwners(t, both)
	}

	owner.roomManager.RemoveGameRoom(closed.ID)
	want := map[roomEntry]string{entry(open): owner.address}
	// A pod with the old list neither removes the room nor brings it back
	indirect.roundWith(t, direct)
	indirect.peers.directory.checkOwners(t, both)
	direct.roundWith(t, owner)
	direct.peers.directory.checkOwners(t, want)
	direct.roundWith(t, indirect)
	direct.peers.directory.checkOwners(t, want)
	indirect.roundWith(t, direct)
	indirect.peers.directory.checkOwners(t, want)
}

func TestRoomDirectory_LostPod_Removed(t *testing.T) {
	t.Parallel()

	t.Run("deleted", func(t *testing.T) {
		t.Parallel()
		pods := startPeers(t, 3)
		lost, other, pod := pods[0], pods[1], pods[2]
		lostRoom, _ := lost.addRoom(t)
		room, _ := other.addRoom(t)
		other.roundWith(t, lost)
		pod.roundWith(t, other)
		pod.peers.directory.checkOwners(t, map[roomEntry]string{entry(lostRoom): lost.address, entry(room): other.address})

		// The other pod still has the list and passes it on
		pod.peers.resolve = resolvesTo(other.address, pod.address)
		for range 2 {
			pod.roundWith(t, other)
			pod.peers.directory.checkOwners(t, map[roomEntry]string{entry(room): other.address})
		}
		other.peers.directory.checkOwners(t, map[roomEntry]string{entry(lostRoom): lost.address})
	})

	t.Run("restarted at the same address", func(t *testing.T) {
		t.Parallel()
		var routes atomic.Pointer[http.ServeMux]
		address, _ := fakePeer(t, func(w http.ResponseWriter, r *http.Request) { routes.Load().ServeHTTP(w, r) })
		start := func() roomEntry {
			server := &peerPod{Server: NewServer(WithPeers("peers.invalid", "4000"))}
			mux := http.NewServeMux()
			server.RegisterInternalRoutes(mux)
			routes.Store(mux)
			room, _ := server.addRoom(t)
			return entry(room)
		}
		pod := startPeers(t, 1, address)[0]
		for range 2 {
			room := start()
			if err := pod.peers.directoryRound(t.Context()); err != nil {
				t.Fatal(err)
			}
			pod.peers.directory.checkOwners(t, map[roomEntry]string{room: address})
		}
	})
}

// StartDirectoryRounds runs rounds until its context ends.
func TestServer_StartDirectoryRounds(t *testing.T) {
	t.Parallel()
	pods := startPeers(t, 2)
	room, _ := pods[0].addRoom(t)
	pods[1].peers.roundInterval = 10 * time.Millisecond
	pods[1].StartDirectoryRounds(t.Context())
	waitUntil(t, "the pod knows the other's room", func() bool {
		return pods[1].peers.directory.owners()[entry(room)] == pods[0].address
	})
	waitUntil(t, "a second round ran", func() bool { return pods[0].directoryRequests.Load() >= 2 })
}
