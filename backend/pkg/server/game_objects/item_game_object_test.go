package game_objects

import (
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

func TestTakeItem_OnlyArrowItemsUseTheSlot(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name      string
		itemType  ItemType
		holds     string
		wantTaken bool
		wantHolds string
	}{
		{name: "arrow item, empty slot", itemType: ItemTypeArrow, wantTaken: true, wantHolds: "new"},
		{name: "arrow item, full slot", itemType: ItemTypeArrow, holds: "old", wantHolds: "old"},
		{name: "player item, empty slot", itemType: ItemTypePlayer, wantTaken: true},
		{name: "player item, full slot", itemType: ItemTypePlayer, holds: "old", wantTaken: true, wantHolds: "old"},
		{name: "room item, empty slot", itemType: ItemTypeRoom, wantTaken: true},
		{name: "room item, full slot", itemType: ItemTypeRoom, holds: "old", wantTaken: true, wantHolds: "old"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, 5, 100, 100)
			player.SetState(constants.StateItem, tt.holds)
			item := NewItemGameObject("item", "new", 100, 100)
			item.itemType = tt.itemType

			event := player.takeItem("room", item, clock.Now())
			if taken := event != nil; taken != tt.wantTaken || item.Taken() != tt.wantTaken {
				t.Errorf("taken = %v, marked as taken = %v, want %v", taken, item.Taken(), tt.wantTaken)
			}
			if got := player.heldItem(); got != tt.wantHolds {
				t.Errorf("the player holds %q, want %q", got, tt.wantHolds)
			}
		})
	}
}

func TestNewItemGameObject_TypeFromList(t *testing.T) {
	t.Parallel()
	for _, kind := range ItemKinds() {
		if got := NewItemGameObject("item", kind.Kind, 0, 0).itemType; got != kind.Type {
			t.Errorf("a %s has type %q, want %q", kind.Kind, got, kind.Type)
		}
	}
}

func TestFire_OnlyArrowItemsGoOnTheArrow(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct{ holds, wantKind string }{
		"arrow item": {holds: constants.ItemKindBomb, wantKind: constants.ItemKindBomb},
		"other item": {holds: "other"},
		"no item":    {},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), 5, 100, 100)
			player.SetState(constants.StateItem, tt.holds)
			click := func(isDown bool) []*GameEvent {
				return player.Handle(NewGameEvent("room", EventPlayerClickInput, map[string]interface{}{
					"playerId": player.GetID(), "button": 0, "isDown": isDown, "x": 300.0, "y": 100.0,
				}, 1, nil), nil).RaisedEvents
			}
			click(true)
			events := click(false)
			if len(events) != 1 {
				t.Fatalf("%d events, want the one that creates the arrow", len(events))
			}
			arrow := events[0].Data["object"].(*ArrowGameObject)
			if got, _ := arrow.GetStateValue(constants.StateKind); got != tt.wantKind {
				t.Errorf("the arrow has kind %q, want %q", got, tt.wantKind)
			}
		})
	}
}
