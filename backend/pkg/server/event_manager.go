package server

import (
	"go-ws-server/pkg/server/game_objects"
	"slices"
	"sort"
	"sync"
)

// HandleEventResult represents the result of handling a set of events
type HandleEventResult struct {
	UpdatedObjects map[string]game_objects.GameObject
	Events         []*game_objects.GameEvent
}

// subscriberList holds the objects subscribed to one event type in subscription order.
type subscriberList struct {
	byID map[string]game_objects.GameObject
	ids  []string
}

// GameEventManager manages game events and subscriptions within a game room
// It is used to handle events and notify subscribed game objects
type GameEventManager struct {
	// Map of EventType -> subscribed objects, visited in subscription order
	subscribedObjects map[game_objects.EventType]*subscriberList
	mutex             sync.RWMutex
}

// NewGameEventManager creates a new GameEventManager
func NewGameEventManager() *GameEventManager {
	return &GameEventManager{
		subscribedObjects: make(map[game_objects.EventType]*subscriberList),
	}
}

// remove drops a subscriber, keeping the order of the rest.
func (l *subscriberList) remove(gameObjectID string) {
	if _, exists := l.byID[gameObjectID]; !exists {
		return
	}
	delete(l.byID, gameObjectID)
	l.ids = slices.DeleteFunc(l.ids, func(id string) bool { return id == gameObjectID })
}

// Subscribe adds a GameObject to the subscription list for a specific event type
func (m *GameEventManager) Subscribe(gameObject game_objects.GameObject, eventType game_objects.EventType) {
	m.mutex.Lock()
	defer m.mutex.Unlock()

	// Initialize the list if it doesn't exist
	subscribers, exists := m.subscribedObjects[eventType]
	if !exists {
		subscribers = &subscriberList{byID: make(map[string]game_objects.GameObject)}
		m.subscribedObjects[eventType] = subscribers
	}

	// Add the GameObject to the subscription list, keeping its place if already subscribed
	id := gameObject.GetID()
	if _, subscribed := subscribers.byID[id]; !subscribed {
		subscribers.ids = append(subscribers.ids, id)
	}
	subscribers.byID[id] = gameObject
}

// SubscribeToAll subscribes a GameObject to all event types it's interested in
func (m *GameEventManager) SubscribeToAll(gameObject game_objects.GameObject) {
	eventTypes := gameObject.GetEventTypes()
	for _, eventType := range eventTypes {
		m.Subscribe(gameObject, eventType)
	}
}

// Unsubscribe removes a GameObject from the subscription list for a specific event type
func (m *GameEventManager) Unsubscribe(gameObject game_objects.GameObject, eventType game_objects.EventType) {
	m.mutex.Lock()
	defer m.mutex.Unlock()

	// Check if the list exists
	subscribers, exists := m.subscribedObjects[eventType]
	if !exists {
		return
	}

	// Remove the GameObject from the subscription list
	subscribers.remove(gameObject.GetID())

	// Clean up empty list
	if len(subscribers.ids) == 0 {
		delete(m.subscribedObjects, eventType)
	}
}

// UnsubscribeAll removes a GameObject from all event subscriptions
func (m *GameEventManager) UnsubscribeAll(gameObjectID string) {
	m.mutex.Lock()
	defer m.mutex.Unlock()

	// Remove the GameObject from all event types
	for eventType, subscribers := range m.subscribedObjects {
		subscribers.remove(gameObjectID)

		// Clean up empty lists
		if len(subscribers.ids) == 0 {
			delete(m.subscribedObjects, eventType)
		}
	}
}

// SubscriptionCount returns the number of (event type, object) subscriptions.
func (m *GameEventManager) SubscriptionCount() int {
	m.mutex.RLock()
	defer m.mutex.RUnlock()

	count := 0
	for _, subscribers := range m.subscribedObjects {
		count += len(subscribers.ids)
	}
	return count
}

// Handle processes an event and returns the updated game objects
func (m *GameEventManager) Handle(
	events []*game_objects.GameEvent,
	roomObjects []game_objects.GameObject,
) *HandleEventResult {

	// Map to track updated and created game objects: ObjectID -> GameObject
	result := &HandleEventResult{
		UpdatedObjects: make(map[string]game_objects.GameObject),
		Events:         make([]*game_objects.GameEvent, 0),
	}

	// Current queue of events to process
	// Stable sorts keep events of equal priority in the order they were raised
	eventQueue := events
	if len(eventQueue) > 1 {
		sort.SliceStable(eventQueue, func(i, j int) bool {
			return eventQueue[i].Priority > eventQueue[j].Priority
		})
	}

	// Next set of events raised by processing the current set
	nextEventQueue := []*game_objects.GameEvent{}

	// Process events until the queue is empty
	for len(eventQueue) > 0 {
		// Get the next event
		currentEvent := eventQueue[0]
		eventQueue = eventQueue[1:]

		// Get the subscribed objects for this event, in subscription order
		m.mutex.RLock()
		var subscribedObjects []game_objects.GameObject
		if subscribers, exists := m.subscribedObjects[currentEvent.EventType]; exists {
			subscribedObjects = make([]game_objects.GameObject, 0, len(subscribers.ids))
			for _, id := range subscribers.ids {
				subscribedObjects = append(subscribedObjects, subscribers.byID[id])
			}
		}
		m.mutex.RUnlock()

		// Process the event for each subscribed object
		for _, gameObject := range subscribedObjects {
			// Handle the event
			gameObjectResult := gameObject.Handle(currentEvent, roomObjects)

			// If the state changed, add to updated objects
			if gameObjectResult.StateChanged {
				result.UpdatedObjects[gameObject.GetID()] = gameObject
			}

			// Add raised events to the next queue
			if len(gameObjectResult.RaisedEvents) > 0 {
				nextEventQueue = append(nextEventQueue, gameObjectResult.RaisedEvents...)
				for _, event := range gameObjectResult.RaisedEvents {
					if m.isExternalEvent(event) {
						result.Events = append(result.Events, event)
					}
				}
			}
		}

		// If the current event queue is empty, process the next queue
		if len(eventQueue) == 0 {
			// Sort nextEventQueue by priority in descending order
			sort.SliceStable(nextEventQueue, func(i, j int) bool {
				return nextEventQueue[i].Priority > nextEventQueue[j].Priority
			})
			eventQueue = nextEventQueue
			nextEventQueue = []*game_objects.GameEvent{}
		}
	}

	return result
}

func (m *GameEventManager) isExternalEvent(event *game_objects.GameEvent) bool {
	return event.EventType == game_objects.EventObjectCreated ||
		event.EventType == game_objects.EventObjectDestroyed ||
		event.EventType == game_objects.EventPlayerDied ||
		event.EventType == game_objects.EventArrowCaught ||
		event.EventType == game_objects.EventExplosion ||
		event.EventType == game_objects.EventShieldPopped ||
		event.EventType == game_objects.EventSwap ||
		event.EventType == game_objects.EventBlink ||
		event.EventType == game_objects.EventJumpPadUsed ||
		event.EventType == game_objects.EventObjectCollision
}
