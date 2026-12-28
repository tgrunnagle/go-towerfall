package game_objects

import (
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// ItemGameObject is an item: an object that a player takes by touching it. It does not
// move. Its kind says what it does for the player.
type ItemGameObject struct {
	*BaseGameObject
	itemType ItemType
}

// NewItemGameObject creates an item of a kind, such as constants.ItemKindBomb, at (x, y).
func NewItemGameObject(id, kind string, x, y float64) *ItemGameObject {
	base := NewBaseGameObject(id, constants.ObjectTypeItem)
	base.SetState(constants.StateX, x)
	base.SetState(constants.StateY, y)
	base.SetState(constants.StateRadius, constants.ItemRadius)
	base.SetState(constants.StateKind, kind)
	return &ItemGameObject{BaseGameObject: base, itemType: itemTypeOf(kind)}
}

// Kind returns the item's kind.
func (i *ItemGameObject) Kind() string {
	kind, _ := i.GetStateValue(constants.StateKind)
	return kind.(string)
}

// Taken reports whether a player has taken the item.
func (i *ItemGameObject) Taken() bool {
	destroyed, exists := i.GetStateValue(constants.StateDestroyed)
	return exists && destroyed.(bool)
}

func (i *ItemGameObject) GetBoundingShape() geo.Shape {
	x, _ := i.GetStateValue(constants.StateX)
	y, _ := i.GetStateValue(constants.StateY)
	return geo.NewCircle(geo.NewPoint(x.(float64), y.(float64)), constants.ItemRadius)
}

// heldItem returns the kind of the arrow item the player holds, or "" if it holds none.
func (p *PlayerGameObject) heldItem() string {
	kind, _ := p.GetStateValue(constants.StateItem)
	return kind.(string)
}

// takeItem gives the player an item it touches and returns the event that removes the item
// from the room. An arrow item goes into the player's slot; if that is full, the item stays
// where it is and takeItem returns nil. Items of the other types do not use the slot. A
// player that has a shield or a hot potato leaves another one where it is too. One that has
// feather boots, a magnet, a cloak or the giant item takes a new one, and its time starts again at
// now, the sim time of the tick that takes the item. A room item starts its effect at now too.
// A taken item is marked destroyed at once, so that nobody else takes it in the same tick, and
// counts as an item pickup unless it is a hot potato.
func (p *PlayerGameObject) takeItem(roomID string, item *ItemGameObject, now time.Time) *GameEvent {
	switch {
	case item.itemType == ItemTypeArrow:
		if p.heldItem() != "" {
			return nil
		}
		p.SetState(constants.StateItem, item.Kind())
	case item.Kind() == constants.ItemKindShield:
		if p.hasShield() {
			return nil
		}
		p.startEffect(constants.ItemKindShield, noEffectEnd)
	case item.Kind() == constants.ItemKindFeatherBoots:
		p.startTimedEffect(constants.ItemKindFeatherBoots, featherBootsDuration, now)
	case item.Kind() == constants.ItemKindMagnet:
		p.startMagnet(now)
	case item.Kind() == constants.ItemKindCloak:
		p.startCloak(now)
	case item.Kind() == constants.ItemKindGiant:
		// It grows at the end of the tick, if it fits
		p.startTimedEffect(constants.ItemKindGiant, giantDuration, now)
	case item.Kind() == constants.ItemKindHotPotato:
		if p.potato != nil {
			return nil
		}
		p.startHotPotato(now)
	case item.Kind() == constants.ItemKindLowGravity:
		p.roomEffects.startLowGravity(now)
	}
	// A hot potato hurts whoever holds it, so taking one is not counted
	if item.Kind() != constants.ItemKindHotPotato {
		p.actionCounts.ItemPickups++
	}
	item.SetState(constants.StateDestroyed, true)
	x, _ := item.GetStateValue(constants.StateX)
	y, _ := item.GetStateValue(constants.StateY)
	return NewGameEvent(
		roomID,
		EventObjectDestroyed,
		map[string]interface{}{
			"objectID": item.GetID(),
			"x":        x,
			"y":        y,
		},
		10,
		item,
	)
}
