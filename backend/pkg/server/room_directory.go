package server

import (
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/google/uuid"
)

// maxRoomListAge is how long after its owner made it a room list is used and passed on.
const maxRoomListAge = 30 * time.Second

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
