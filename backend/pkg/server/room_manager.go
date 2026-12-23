package server

import (
	"errors"
	"net/netip"
	"strings"
	"sync"
	"time"
)

var (
	// errTooManyRooms is the refusal of a room because too many of its kind exist
	errTooManyRooms = errors.New("too many rooms")
	// errTooManyOpenRooms is the refusal of a room because its creator has too many
	errTooManyOpenRooms = errors.New("too many open rooms of one client")
	// errRoomCodeTaken is the refusal of a room because another room has its code
	errRoomCodeTaken = errors.New("room code taken")
)

type RoomManager struct {
	gameRooms map[string]*GameRoom
	// steppedRooms counts the stepped rooms in gameRooms
	steppedRooms int
	// listVersion is the version of the last list that listRooms returned
	listVersion int64
	roomLock    sync.Mutex
}

func NewRoomManager() *RoomManager {
	return &RoomManager{
		gameRooms: make(map[string]*GameRoom),
		// So that the versions also rise when the server restarts
		listVersion: time.Now().UnixNano(),
	}
}

// AddGameRoomBelowLimit adds a room. It returns errTooManyRooms if maxRooms rooms of its
// kind, stepped or not, already exist, and errTooManyOpenRooms if the client that created it
// has MaxOpenRoomsPerClient. Below the limits it returns errRoomCodeTaken if a room with the
// same code exists. If the room is added, onAdd runs before anyone can find it. onAdd must not
// use the RoomManager.
func (s *RoomManager) AddGameRoomBelowLimit(room *GameRoom, maxRooms int, onAdd func()) error {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()
	if s.hasMaxOpenRoomsLocked(room.creator) {
		return errTooManyOpenRooms
	}
	existing := s.steppedRooms
	if !room.IsStepped() {
		existing = len(s.gameRooms) - s.steppedRooms
	}
	if existing >= maxRooms {
		return errTooManyRooms
	}
	if _, taken := s.roomByCodeLocked(room.RoomCode); taken {
		return errRoomCodeTaken
	}
	onAdd()
	s.addLocked(room)
	return nil
}

// HasMaxOpenRooms reports whether MaxOpenRoomsPerClient rooms that client created exist. It never
// does for the zero value, which is everyone while the client limits are off.
func (s *RoomManager) HasMaxOpenRooms(client netip.Prefix) bool {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()
	return s.hasMaxOpenRoomsLocked(client)
}

// hasMaxOpenRoomsLocked is HasMaxOpenRooms for a caller that holds roomLock.
func (s *RoomManager) hasMaxOpenRoomsLocked(client netip.Prefix) bool {
	if !client.IsValid() {
		return false
	}
	open := 0
	for _, room := range s.gameRooms {
		if room.creator == client {
			open++
		}
	}
	return open >= MaxOpenRoomsPerClient
}

// addLocked adds a room; the caller must hold roomLock.
func (s *RoomManager) addLocked(room *GameRoom) {
	if old, exists := s.gameRooms[room.ID]; exists && old.IsStepped() {
		s.steppedRooms--
	}
	s.gameRooms[room.ID] = room
	if room.IsStepped() {
		s.steppedRooms++
	}
}

// RemoveGameRoom stops and removes a room, and reports whether it was there.
func (s *RoomManager) RemoveGameRoom(roomID string) bool {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()
	room, exists := s.gameRooms[roomID]
	if exists {
		// Stop the room's tick loop before removing
		room.StopTickLoop()
		delete(s.gameRooms, roomID)
		if room.IsStepped() {
			s.steppedRooms--
		}
	}
	return exists
}

func (s *RoomManager) GetGameRoom(roomID string) (*GameRoom, bool) {
	s.roomLock.Lock()
	room, exists := s.gameRooms[roomID]
	s.roomLock.Unlock()
	return room, exists
}

func (s *RoomManager) GetGameRoomByCode(roomCode string) (*GameRoom, bool) {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()
	return s.roomByCodeLocked(roomCode)
}

// roomByCodeLocked is GetGameRoomByCode for a caller that holds roomLock.
func (s *RoomManager) roomByCodeLocked(roomCode string) (*GameRoom, bool) {
	roomCode = strings.ToUpper(roomCode)
	for _, room := range s.gameRooms {
		if room.RoomCode == roomCode {
			return room, true
		}
	}
	return nil, false
}

func (s *RoomManager) GetGameRoomIDs() []string {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()

	var ids []string
	for id := range s.gameRooms {
		ids = append(ids, id)
	}
	return ids
}

// listRooms returns the ID and code of every room, and a version that is higher with each
// call. Both come from one hold of roomLock, so a list with a higher version is never older.
func (s *RoomManager) listRooms() (version int64, rooms []roomEntry) {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()

	s.listVersion++
	rooms = make([]roomEntry, 0, len(s.gameRooms))
	for _, room := range s.gameRooms {
		rooms = append(rooms, roomEntry{ID: room.ID, Code: room.RoomCode})
	}
	return s.listVersion, rooms
}

// GetTrainingRooms returns all active training game rooms.
func (s *RoomManager) GetTrainingRooms() []*GameRoom {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()

	var rooms []*GameRoom
	for _, room := range s.gameRooms {
		if room.IsTrainingMode() {
			rooms = append(rooms, room)
		}
	}
	return rooms
}
