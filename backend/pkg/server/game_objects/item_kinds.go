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
		Description: "Your next arrow goes boom. Stand well back.",
	},
	{
		Kind:        constants.ItemKindShield,
		Type:        ItemTypePlayer,
		Name:        "Shield",
		Description: "Cheats death exactly once, then pops.",
	},
	{
		Kind:        constants.ItemKindSwap,
		Type:        ItemTypeArrow,
		Name:        "Swap arrow",
		Description: "Trade places with whoever you hit. No refunds.",
	},
	{
		Kind:        constants.ItemKindBouncy,
		Type:        ItemTypeArrow,
		Name:        "Bouncy arrow",
		Description: "Three ricochets, then it forgets who fired it.",
	},
	{
		Kind:        constants.ItemKindMine,
		Type:        ItemTypeArrow,
		Name:        "Sticky mine",
		Description: "It sticks, it blinks, it waits. Even for you.",
	},
	{
		Kind:        constants.ItemKindSplit,
		Type:        ItemTypeArrow,
		Name:        "Split arrow",
		Description: "Three arrows for the price of one. Spread the love.",
	},
	{
		Kind:        constants.ItemKindGhost,
		Type:        ItemTypeArrow,
		Name:        "Ghost arrow",
		Description: "Walls are only a suggestion, for two seconds.",
	},
	{
		Kind:        constants.ItemKindBlink,
		Type:        ItemTypeArrow,
		Name:        "Blink arrow",
		Description: "You teleport to where your next arrow lands or hits.",
	},
	{
		Kind:        constants.ItemKindBlackHole,
		Type:        ItemTypeArrow,
		Name:        "Black hole",
		Description: "Where it lands, everything falls in. Mind your own feet.",
	},
	{
		Kind:        constants.ItemKindRecall,
		Type:        ItemTypeArrow,
		Name:        "Recall arrow",
		Description: "It flies home to you, through any wall. Deadly both ways.",
	},
	{
		Kind:        constants.ItemKindFeatherBoots,
		Type:        ItemTypePlayer,
		Name:        "Feather boots",
		Description: "One more air move and a gentle fall, for eight seconds.",
	},
	{
		Kind:        constants.ItemKindMagnet,
		Type:        ItemTypePlayer,
		Name:        "Magnet",
		Description: "Every arrow on the ground comes to you, for five seconds.",
	},
	{
		Kind:        constants.ItemKindCloak,
		Type:        ItemTypePlayer,
		Name:        "Cloak",
		Description: "Six seconds of nobody there, but for a shimmer. Shooting blows it.",
	},
	{
		Kind:        constants.ItemKindGiant,
		Type:        ItemTypePlayer,
		Name:        "Giant",
		Description: "Twice the size for eight seconds. Land hard, and the ground shakes.",
	},
	{
		Kind:        constants.ItemKindHotPotato,
		Type:        ItemTypePlayer,
		Name:        "Hot potato",
		Description: "A present! It goes boom in six seconds. Touch someone to share.",
	},
	{
		Kind:        constants.ItemKindLowGravity,
		Type:        ItemTypeRoom,
		Name:        "Low gravity",
		Description: "Eight seconds of moon physics for everyone. Floaty arrows too.",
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
