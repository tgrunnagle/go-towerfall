package game_objects

import (
	"slices"

	"go-ws-server/pkg/server/constants"
)

// ItemType says when an item acts, and on what.
type ItemType string

const (
	// ItemTypeArrow is an item that waits in its holder's one slot and changes the next
	// arrow the holder fires
	ItemTypeArrow ItemType = "arrow"
	// ItemTypePlayer is an item that acts on the player at once when taken
	ItemTypePlayer ItemType = "player"
	// ItemTypeRoom is an item that acts on everyone at once when taken
	ItemTypeRoom ItemType = "room"
)

// ItemKind describes one kind of item.
type ItemKind struct {
	Kind        string   `json:"kind"`
	Type        ItemType `json:"type"`
	Name        string   `json:"name"`
	Description string   `json:"description"`
}

// itemKinds is every kind of item that can drop. A kind is added once it works.
var itemKinds = []ItemKind{
	{
		Kind:        constants.ItemKindBomb,
		Type:        ItemTypeArrow,
		Name:        "Bomb",
		Description: "Your next arrow explodes where it lands or hits.",
	},
	{
		Kind:        constants.ItemKindShield,
		Type:        ItemTypePlayer,
		Name:        "Shield",
		Description: "It saves you from one death, then pops.",
	},
	{
		Kind:        constants.ItemKindSwap,
		Type:        ItemTypeArrow,
		Name:        "Swap arrow",
		Description: "Your next arrow trades your place with the player it hits. It kills nobody.",
	},
	{
		Kind:        constants.ItemKindBouncy,
		Type:        ItemTypeArrow,
		Name:        "Bouncy arrow",
		Description: "Your next arrow bounces off blocks three times, and can then hit you too.",
	},
	{
		Kind:        constants.ItemKindMine,
		Type:        ItemTypeArrow,
		Name:        "Sticky mine",
		Description: "Your next arrow becomes a mine where it lands, and explodes when anyone comes near.",
	},
	{
		Kind:        constants.ItemKindSplit,
		Type:        ItemTypeArrow,
		Name:        "Split arrow",
		Description: "Your next shot fires three arrows in a fan and costs one.",
	},
}

// ItemKinds returns every kind of item that can drop.
func ItemKinds() []ItemKind {
	return slices.Clone(itemKinds)
}

// itemTypeOf returns the type of a kind, or "" for a kind that is not listed.
func itemTypeOf(kind string) ItemType {
	for _, k := range itemKinds {
		if k.Kind == kind {
			return k.Type
		}
	}
	return ""
}
