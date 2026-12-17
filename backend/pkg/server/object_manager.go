package server

import (
	"errors"
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
	"log"
	"slices"
	"sync"
)

type GameObjectManagerHandleEventResult struct {
	AddedObjects   map[string]game_objects.GameObject
	RemovedObjects map[string]game_objects.GameObject
}

// GameObjectManager manages a collection of game objects
type GameObjectManager struct {
	Objects map[string]game_objects.GameObject
	// order holds the IDs of the live (non-nil) entries of Objects in insertion
	// order, so a tick visits objects in the same order in every room.
	order []string
	Mutex sync.RWMutex
	// gameMap is the map whose objects the room holds besides Objects, the one owner of
	// the room's map. It is guarded by Mutex: the start of a round can put another map in
	// its place
	gameMap game_maps.Map
}

// NewGameObjectManager creates a new GameObjectManager
func NewGameObjectManager(gameMap game_maps.Map) *GameObjectManager {
	return &GameObjectManager{
		Objects: make(map[string]game_objects.GameObject),
		gameMap: gameMap,
	}
}

// AddObject adds a game object to the manager
func (m *GameObjectManager) AddObject(obj game_objects.GameObject) {
	m.Mutex.Lock()
	defer m.Mutex.Unlock()

	id := obj.GetID()
	if m.Objects[id] == nil {
		m.order = append(m.order, id)
	}
	m.Objects[id] = obj
}

// RemoveObject removes a game object from the manager
func (m *GameObjectManager) RemoveObject(id string) {
	m.Mutex.Lock()
	defer m.Mutex.Unlock()

	m.removeLocked(id)
}

// removeLocked removes a game object; the caller must hold Mutex for writing.
func (m *GameObjectManager) removeLocked(id string) {
	if m.Objects[id] != nil {
		m.order = slices.DeleteFunc(m.order, func(other string) bool { return other == id })
	}
	// TODO figure out how to clean up Objects without dereference errors elsewhere
	m.Objects[id] = nil
}

// CurrentMap returns the map whose objects the manager holds. It may be called on any
// goroutine.
func (m *GameObjectManager) CurrentMap() game_maps.Map {
	m.Mutex.RLock()
	defer m.Mutex.RUnlock()
	return m.gameMap
}

// setMap puts another map in place of the current one. Its objects take the place of the
// old map's at once. The caller must move their event subscriptions.
func (m *GameObjectManager) setMap(gameMap game_maps.Map) {
	m.Mutex.Lock()
	defer m.Mutex.Unlock()
	m.gameMap = gameMap
}

// GetObject gets a game object by ID
func (m *GameObjectManager) GetObject(id string) (game_objects.GameObject, bool) {
	m.Mutex.RLock()
	defer m.Mutex.RUnlock()

	// Check dynamic objects first
	if obj, exists := m.Objects[id]; exists {
		return obj, true
	}

	// Check map objects
	if m.gameMap != nil {
		if obj, exists := m.gameMap.GetObjects()[id]; exists {
			return obj, true
		}
	}

	return nil, false
}

func (m *GameObjectManager) GetObjectIDs() []string {
	m.Mutex.RLock()
	defer m.Mutex.RUnlock()

	var ids []string
	// Add dynamic objects
	for id := range m.Objects {
		ids = append(ids, id)
	}
	// Add map objects
	if m.gameMap != nil {
		for id := range m.gameMap.GetObjects() {
			ids = append(ids, id)
		}
	}
	return ids
}

// GetAllObjects returns all game objects in a stable order: map objects in the
// order the map was built in, then dynamic objects in insertion order.
func (m *GameObjectManager) GetAllObjects() []game_objects.GameObject {
	m.Mutex.RLock()
	defer m.Mutex.RUnlock()

	var mapObjects []game_objects.GameObject
	if m.gameMap != nil {
		mapObjects = m.gameMap.GetOrderedObjects()
	}
	result := make([]game_objects.GameObject, 0, len(mapObjects)+len(m.order))
	result = append(result, mapObjects...)
	for _, id := range m.order {
		result = append(result, m.Objects[id])
	}
	return result
}

// GetAllStates returns the state of all game objects including map objects
func (m *GameObjectManager) GetAllStates() map[string]map[string]interface{} {
	return statesOf(m.GetAllObjects())
}

// statesOf returns the state of each object by its ID. Callers must not hold a
// manager's Mutex: a player's GetState waits for the event the player is handling,
// and a respawn reads the manager from inside one.
func statesOf(objects []game_objects.GameObject) map[string]map[string]interface{} {
	states := make(map[string]map[string]interface{}, len(objects))
	for _, obj := range objects {
		states[obj.GetID()] = obj.GetState()
	}
	return states
}

// ClearNonPlayerObjects removes all non-player objects (arrows, bullets, etc.) from the manager
// and returns their IDs, so the caller can drop their event subscriptions.
// This is used during game reset to clear the arena while keeping players. Unlike
// RemoveObject it deletes the entries outright, and it also deletes the nil entries
// that objects destroyed during play leave behind, so the manager does not grow
// from one episode to the next.
func (m *GameObjectManager) ClearNonPlayerObjects() []string {
	m.Mutex.Lock()
	defer m.Mutex.Unlock()

	var removed []string
	for _, id := range slices.Clone(m.order) {
		// Keep player objects, remove everything else (arrows, bullets, etc.)
		if m.Objects[id].GetObjectType() != constants.ObjectTypePlayer {
			m.removeLocked(id)
			removed = append(removed, id)
		}
	}
	for id, obj := range m.Objects {
		if obj == nil {
			delete(m.Objects, id)
		}
	}
	return removed
}

// Len returns the number of entries in Objects, including the nil entries that
// removed objects leave behind.
func (m *GameObjectManager) Len() int {
	m.Mutex.RLock()
	defer m.Mutex.RUnlock()
	return len(m.Objects)
}

// GetDynamicStates returns the states of the dynamic objects (players, arrows and
// the like), leaving out the map's objects.
func (m *GameObjectManager) GetDynamicStates() map[string]map[string]interface{} {
	m.Mutex.RLock()
	objects := make([]game_objects.GameObject, 0, len(m.order))
	for _, id := range m.order {
		objects = append(objects, m.Objects[id])
	}
	m.Mutex.RUnlock()

	return statesOf(objects)
}

// GetPlayerIDs returns the IDs of the player objects in insertion order.
func (m *GameObjectManager) GetPlayerIDs() []string {
	m.Mutex.RLock()
	defer m.Mutex.RUnlock()

	var ids []string
	for _, id := range m.order {
		if m.Objects[id].GetObjectType() == constants.ObjectTypePlayer {
			ids = append(ids, id)
		}
	}
	return ids
}

func (m *GameObjectManager) HandleEvent(e *game_objects.GameEvent) (*GameObjectManagerHandleEventResult, error) {
	if e == nil {
		return &GameObjectManagerHandleEventResult{}, nil
	}
	switch e.EventType {
	case game_objects.EventObjectCreated:
		gameObject, ok := e.Data["object"].(game_objects.GameObject)
		if !ok {
			log.Printf("Invalid event data: %v", e)
			return nil, errors.New("invalid event data")
		}

		_, exists := m.Objects[gameObject.GetID()]
		if exists {
			log.Printf("Object %s already exists", gameObject.GetID())
			return &GameObjectManagerHandleEventResult{}, nil
		}
		m.AddObject(gameObject)

		// TODO better way to clean this up so it doesn't end up sent to the client
		delete(e.Data, "object")
		e.Data["objectID"] = gameObject.GetID()

		return &GameObjectManagerHandleEventResult{
			AddedObjects: map[string]game_objects.GameObject{
				gameObject.GetID(): gameObject,
			},
		}, nil
	case game_objects.EventObjectDestroyed:
		id, exists := e.Data["objectID"].(string)
		if !exists {
			log.Printf("Invalid event data: %v", e)
			return nil, errors.New("invalid event data")
		}

		m.RemoveObject(id)
		return &GameObjectManagerHandleEventResult{
			RemovedObjects: map[string]game_objects.GameObject{
				id: nil,
			},
		}, nil
	default:
		return &GameObjectManagerHandleEventResult{}, nil
	}
}
