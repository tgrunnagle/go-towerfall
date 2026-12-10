package server

import (
	"strings"
	"sync"
)

type RoomManager struct {
	gameRooms map[string]*GameRoom
	// steppedRooms counts the stepped rooms in gameRooms
	steppedRooms int
	roomLock     sync.Mutex
}

func NewRoomManager() *RoomManager {
	return &RoomManager{
		gameRooms: make(map[string]*GameRoom),
	}
}

func (s *RoomManager) AddGameRoom(room *GameRoom) {
	s.roomLock.Lock()
	s.addLocked(room)
	s.roomLock.Unlock()
}

// AddSteppedGameRoom adds a stepped room unless maxStepped stepped rooms already
// exist, and reports whether it was added.
func (s *RoomManager) AddSteppedGameRoom(room *GameRoom, maxStepped int) bool {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()
	if s.steppedRooms >= maxStepped {
		return false
	}
	s.addLocked(room)
	return true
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

func (s *RoomManager) RemoveGameRoom(roomID string) {
	s.roomLock.Lock()
	room, exists := s.gameRooms[roomID]
	if exists {
		// Stop the room's tick loop before removing
		room.StopTickLoop()
		delete(s.gameRooms, roomID)
		if room.IsStepped() {
			s.steppedRooms--
		}
	}
	s.roomLock.Unlock()
}

func (s *RoomManager) GetGameRoom(roomID string) (*GameRoom, bool) {
	s.roomLock.Lock()
	room, exists := s.gameRooms[roomID]
	s.roomLock.Unlock()
	return room, exists
}

func (s *RoomManager) GetNumberOfConnectedPlayers(roomID string) (int, bool) {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()

	room, exists := s.gameRooms[roomID]
	if !exists {
		return 0, false
	}
	return room.GetNumberOfConnectedPlayers(), true
}

func (s *RoomManager) GetGameRoomByCode(roomCode string) (*GameRoom, bool) {
	s.roomLock.Lock()
	defer s.roomLock.Unlock()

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
