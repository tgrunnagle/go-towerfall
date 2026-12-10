package server

import (
	"slices"
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
)

const (
	testEventA game_objects.EventType = "test_a"
	testEventB game_objects.EventType = "test_b"
)

// recordingObject logs "<id>:<tag>" for every event it handles, where tag is the
// event's Data["tag"], and raises the events in raises when it handles testEventA.
type recordingObject struct {
	*game_objects.BaseGameObject
	eventTypes []game_objects.EventType
	raises     []*game_objects.GameEvent
	log        *[]string
}

func newRecordingObject(id string, log *[]string, eventTypes ...game_objects.EventType) *recordingObject {
	return &recordingObject{
		BaseGameObject: game_objects.NewBaseGameObject(id, constants.ObjectTypeBlock),
		eventTypes:     eventTypes,
		log:            log,
	}
}

func (o *recordingObject) GetEventTypes() []game_objects.EventType {
	return o.eventTypes
}

func (o *recordingObject) Handle(event *game_objects.GameEvent, _ []game_objects.GameObject) *game_objects.GameObjectHandleEventResult {
	tag, _ := event.Data["tag"].(string)
	*o.log = append(*o.log, o.GetID()+":"+tag)
	if event.EventType == testEventA {
		return game_objects.NewGameObjectHandleEventResult(false, o.raises)
	}
	return game_objects.NewGameObjectHandleEventResult(false, nil)
}

func taggedEvent(eventType game_objects.EventType, tag string, priority int) *game_objects.GameEvent {
	return game_objects.NewGameEvent("room", eventType, map[string]interface{}{"tag": tag}, priority, nil)
}

func TestGameEventManagerHandle_SubscriptionChanges_SubscriptionOrder(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		setup func(m *GameEventManager, objects map[string]*recordingObject)
		want  []string
	}{
		{
			name: "subscribers are visited in subscription order",
			setup: func(m *GameEventManager, o map[string]*recordingObject) {
				m.SubscribeToAll(o["c"])
				m.SubscribeToAll(o["a"])
				m.SubscribeToAll(o["b"])
			},
			want: []string{"c:x", "a:x", "b:x"},
		},
		{
			name: "re-subscribing keeps the original place without duplicates",
			setup: func(m *GameEventManager, o map[string]*recordingObject) {
				m.SubscribeToAll(o["a"])
				m.SubscribeToAll(o["b"])
				m.SubscribeToAll(o["a"])
			},
			want: []string{"a:x", "b:x"},
		},
		{
			name: "unsubscribe keeps the rest in order and re-subscribe goes to the end",
			setup: func(m *GameEventManager, o map[string]*recordingObject) {
				m.SubscribeToAll(o["a"])
				m.SubscribeToAll(o["b"])
				m.SubscribeToAll(o["c"])
				m.Unsubscribe(o["a"], testEventA)
				m.SubscribeToAll(o["a"])
			},
			want: []string{"b:x", "c:x", "a:x"},
		},
		{
			name: "UnsubscribeAll removes the object from every event type",
			setup: func(m *GameEventManager, o map[string]*recordingObject) {
				m.SubscribeToAll(o["a"])
				m.SubscribeToAll(o["b"])
				m.UnsubscribeAll("b")
			},
			want: []string{"a:x"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var log []string
			objects := map[string]*recordingObject{}
			for _, id := range []string{"a", "b", "c"} {
				objects[id] = newRecordingObject(id, &log, testEventA, testEventB)
			}
			manager := NewGameEventManager()
			tt.setup(manager, objects)

			manager.Handle([]*game_objects.GameEvent{taggedEvent(testEventA, "x", 1)}, nil)
			if !slices.Equal(log, tt.want) {
				t.Errorf("handled %v, want %v", log, tt.want)
			}
		})
	}
}

func TestGameEventManagerHandle_EqualPriorities_KeepRaiseOrder(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		events []*game_objects.GameEvent
		raises []*game_objects.GameEvent
		want   []string
	}{
		{
			name: "input events sort by priority, equal priorities keep their order",
			events: []*game_objects.GameEvent{
				taggedEvent(testEventB, "1", 1),
				taggedEvent(testEventB, "2", 1),
				taggedEvent(testEventB, "3", 5),
				taggedEvent(testEventB, "4", 1),
				taggedEvent(testEventB, "5", 5),
			},
			want: []string{"r:3", "r:5", "r:1", "r:2", "r:4"},
		},
		{
			name:   "raised events sort by priority, equal priorities keep raise order",
			events: []*game_objects.GameEvent{taggedEvent(testEventA, "start", 1)},
			raises: []*game_objects.GameEvent{
				taggedEvent(testEventB, "1", 1),
				taggedEvent(testEventB, "2", 10),
				taggedEvent(testEventB, "3", 1),
				taggedEvent(testEventB, "4", 1),
			},
			want: []string{"r:start", "r:2", "r:1", "r:3", "r:4"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			var log []string
			recorder := newRecordingObject("r", &log, testEventA, testEventB)
			recorder.raises = tt.raises
			manager := NewGameEventManager()
			manager.SubscribeToAll(recorder)

			manager.Handle(tt.events, nil)
			if !slices.Equal(log, tt.want) {
				t.Errorf("handled %v, want %v", log, tt.want)
			}
		})
	}
}
