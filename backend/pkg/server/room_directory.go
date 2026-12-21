package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

// RoomDirectoryPort is the port on which a server that has peers serves its room directory.
// The directory has every room code, so it is not on the port that the internet can reach.
const RoomDirectoryPort = "4002"

const (
	// roomDirectoryPath is where a peer answers with its room directory.
	roomDirectoryPath = "/internal/roomDirectory"

	// directoryRoundInterval is the time from the end of a round to the start of the next.
	directoryRoundInterval = 2 * time.Second
	// directoryRoundTimeout bounds a round, resolving the peers included.
	directoryRoundTimeout = 2 * time.Second
	// maxRoomDirectoryBytes caps the answer of a peer.
	maxRoomDirectoryBytes = 1 << 20
	// failedRoundsLogged is how many rounds in a row fail before the log says so.
	failedRoundsLogged = 5

	// maxRoomListAge is how long after its owner made it a room list is used and passed on.
	maxRoomListAge = 30 * time.Second
)

// roomEntry is one room of a room list.
type roomEntry struct {
	ID   string `json:"id"`
	Code string `json:"code"`
}

// roomList is all rooms that one owner held at one moment.
type roomList struct {
	// Server is the random ID of the owner's process
	Server string `json:"server"`
	// Version is higher for every later list of the same owner
	Version int64       `json:"version"`
	Rooms   []roomEntry `json:"rooms"`
}

// learnedRoomList is a room list as a peer passes it on.
type learnedRoomList struct {
	roomList
	// Address is the owner's host:port, as peers.resolve returns it
	Address string `json:"address"`
	// AgeMs is how long ago the owner made the list. An age needs no clock that the pods
	// share. It may be too high, but never too low
	AgeMs int64 `json:"ageMs"`
}

// roomDirectoryAnswer is the answer to GET /internal/roomDirectory.
type roomDirectoryAnswer struct {
	Own     roomList          `json:"own"`
	Learned []learnedRoomList `json:"learned"`
}

// heldRoomList is a room list in the directory. Its Rooms are never changed, only replaced,
// as an answer can still be reading them.
type heldRoomList struct {
	roomList
	// madeAt is when the owner made the list, on this server's clock. It may be too early,
	// but never too late
	madeAt time.Time
}

// roomDirectory is what a server knows about which peer owns which rooms. It never has the
// server's own rooms.
type roomDirectory struct {
	// server is the random ID of this process
	server string
	now    func() time.Time

	// mu guards the fields below. Its holder takes no other lock and makes no network call
	mu sync.Mutex
	// lists has the last known room list of each owner, by the owner's address
	lists map[string]heldRoomList
	// ownAddresses are the addresses that turned out to be this server
	ownAddresses map[string]bool
}

func newRoomDirectory() *roomDirectory {
	return &roomDirectory{
		server:       uuid.NewString(),
		now:          time.Now,
		lists:        make(map[string]heldRoomList),
		ownAddresses: make(map[string]bool),
	}
}

// find returns the owner's address and the ID of the room that key names as value. If more
// than one owner has a room with the code, the one with the newest list wins.
func (d *roomDirectory) find(key roomKey, value string) (address, roomID string, found bool) {
	if key == roomKeyCode {
		value = strings.ToUpper(value)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.dropExpiredLocked()
	var newest time.Time
	for owner, list := range d.lists {
		for _, room := range list.Rooms {
			named := room.ID
			if key == roomKeyCode {
				named = room.Code
			}
			if named == value && (!found || list.madeAt.After(newest)) {
				address, roomID, found, newest = owner, room.ID, true, list.madeAt
			}
		}
	}
	return address, roomID, found
}

// forget removes a room that its owner no longer holds.
func (d *roomDirectory) forget(address, roomID string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	list, exists := d.lists[address]
	if !exists {
		return
	}
	list.Rooms = slices.DeleteFunc(slices.Clone(list.Rooms), func(room roomEntry) bool { return room.ID == roomID })
	d.lists[address] = list
}

// keepOnly drops the lists of owners that are not among addresses, all peers there are.
func (d *roomDirectory) keepOnly(addresses []string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for address := range d.lists {
		if !slices.Contains(addresses, address) {
			delete(d.lists, address)
		}
	}
}

// others returns the addresses that are not known to be this server.
func (d *roomDirectory) others(addresses []string) []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return slices.DeleteFunc(slices.Clone(addresses), func(address string) bool { return d.ownAddresses[address] })
}

// learned returns the lists to pass on to a peer.
func (d *roomDirectory) learned() []learnedRoomList {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.dropExpiredLocked()
	now := d.now()
	lists := make([]learnedRoomList, 0, len(d.lists))
	for address, list := range d.lists {
		// Rounded up, so that the age is not too low
		age := (now.Sub(list.madeAt) + time.Millisecond - 1) / time.Millisecond
		lists = append(lists, learnedRoomList{roomList: list.roomList, Address: address, AgeMs: int64(age)})
	}
	return lists
}

// merge takes over the answer of the peer at address, which was asked at askedAt. peers are
// the addresses of all peers there are. It reports whether the peer is this server itself, and
// then takes over nothing.
func (d *roomDirectory) merge(address string, answer roomDirectoryAnswer, askedAt time.Time, peers []string) (isSelf bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if answer.Own.Server == d.server {
		d.addOwnAddressLocked(address)
		return true
	}

	// The owner knows best, also when it restarted on a node whose clock is behind
	d.lists[address] = heldRoomList{roomList: answer.Own, madeAt: askedAt}

	for _, list := range answer.Learned {
		if list.Address == address || !slices.Contains(peers, list.Address) ||
			list.AgeMs < 0 || list.AgeMs > maxRoomListAge.Milliseconds() {
			continue
		}
		if list.Server == d.server {
			d.addOwnAddressLocked(list.Address)
		}
		if d.ownAddresses[list.Address] {
			continue
		}
		if held, exists := d.lists[list.Address]; exists && list.Version <= held.Version {
			continue
		}
		madeAt := askedAt.Add(-time.Duration(list.AgeMs) * time.Millisecond)
		d.lists[list.Address] = heldRoomList{roomList: list.roomList, madeAt: madeAt}
	}
	d.dropExpiredLocked()
	return false
}

// addOwnAddressLocked remembers that an address is this server, and drops what a server that
// had the address before may have left. The caller must hold mu.
func (d *roomDirectory) addOwnAddressLocked(address string) {
	d.ownAddresses[address] = true
	delete(d.lists, address)
}

// dropExpiredLocked drops the lists that are older than maxRoomListAge. The caller must hold mu.
func (d *roomDirectory) dropExpiredLocked() {
	now := d.now()
	for address, list := range d.lists {
		if now.Sub(list.madeAt) > maxRoomListAge {
			delete(d.lists, address)
		}
	}
}

// HasPeers reports whether the server has peers, and so a room directory to serve on
// RoomDirectoryPort.
func (s *Server) HasPeers() bool { return s.peers != nil }

// StartDirectoryRounds starts the rounds that keep the room directory up to date, until ctx
// ends. Without peers it does nothing. Call it at most once.
func (s *Server) StartDirectoryRounds(ctx context.Context) {
	if s.peers == nil {
		return
	}
	go func() {
		for ctx.Err() == nil {
			s.peers.runDirectoryRound(ctx)
			select {
			case <-ctx.Done():
			case <-time.After(directoryRoundInterval):
			}
		}
	}()
}

// handleRoomDirectory handles GET /internal/roomDirectory, with which a peer copies what this
// server knows about which peer owns which rooms.
func (s *Server) handleRoomDirectory(w http.ResponseWriter, _ *http.Request) {
	version, rooms := s.roomManager.listRooms()
	w.Header().Set("Content-Type", "application/json")
	writeJSON(w, roomDirectoryAnswer{
		Own:     roomList{Server: s.peers.directory.server, Version: version, Rooms: rooms},
		Learned: s.peers.directory.learned(),
	})
}

// runDirectoryRound runs one round and logs when the rounds stop working and when they work
// again. Only one may run at a time.
func (p *peers) runDirectoryRound(ctx context.Context) {
	err := p.directoryRound(ctx)
	if err == nil {
		if p.failedRounds >= failedRoundsLogged {
			log.Printf("The room directory is updated again, after %d failed rounds", p.failedRounds)
		}
		p.failedRounds = 0
		return
	}
	p.failedRounds++
	if p.failedRounds == failedRoundsLogged {
		log.Printf("The room directory could not be updated in %d rounds in a row: %v", p.failedRounds, err)
	}
}

// directoryRound copies the room directory of one peer, chosen at random. Having no other
// peer is not an error.
func (p *peers) directoryRound(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, directoryRoundTimeout)
	defer cancel()

	addresses, err := p.resolvePeers(ctx)
	if err != nil {
		return err
	}
	others := p.directory.others(addresses)
	p.shuffle(others)
	for _, address := range others {
		askedAt := p.directory.now()
		answer, err := p.askDirectory(ctx, address)
		if err != nil {
			return fmt.Errorf("ask peer %s for its room directory: %w", address, err)
		}
		if isSelf := p.directory.merge(address, answer, askedAt, addresses); !isSelf {
			return nil
		}
	}
	return nil
}

// askDirectory asks one peer for its room directory.
func (p *peers) askDirectory(ctx context.Context, address string) (roomDirectoryAnswer, error) {
	var answer roomDirectoryAnswer
	target := url.URL{Scheme: "http", Host: p.directoryAddress(address), Path: roomDirectoryPath}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target.String(), nil)
	if err != nil {
		return answer, err
	}
	resp, err := p.transport.RoundTrip(req)
	if err != nil {
		return answer, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return answer, fmt.Errorf("unexpected status %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxRoomDirectoryBytes+1))
	if err != nil {
		return answer, fmt.Errorf("read the answer: %w", err)
	}
	if len(body) > maxRoomDirectoryBytes {
		return answer, fmt.Errorf("the answer has more than %d bytes", maxRoomDirectoryBytes)
	}
	if err := json.Unmarshal(body, &answer); err != nil {
		return answer, fmt.Errorf("decode the answer: %w", err)
	}
	if answer.Own.Server == "" {
		return answer, errors.New("the answer names no server")
	}
	return answer, nil
}
