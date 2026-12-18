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
		Description: "Your next arrow explodes. Aim carefully. Or don't. Gary didn't.",
	},
	{
		Kind:        constants.ItemKindShield,
		Type:        ItemTypePlayer,
		Name:        "Shield",
		Description: "Survive one hit. Congratulations, you've unlocked a brief extension of your suffering.",
	},
	{
		Kind:        constants.ItemKindSwap,
		Type:        ItemTypeArrow,
		Name:        "Swap arrow",
		Description: "Trade places with whoever you hit. Nothing personal. I just wanted your spot.",
	},
	{
		Kind:        constants.ItemKindBouncy,
		Type:        ItemTypeArrow,
		Name:        "Bouncy arrow",
		Description: "Bounces three times. Has no idea where it's going. Neither do you.",
	},
	{
		Kind:        constants.ItemKindMine,
		Type:        ItemTypeArrow,
		Name:        "Sticky mine",
		Description: "Sticks, blinks, and makes everyone uncomfortable. Especially you: it goes off for its owner too.",
	},
	{
		Kind:        constants.ItemKindSplit,
		Type:        ItemTypeArrow,
		Name:        "Split arrow",
		Description: "Three arrows for the price of one. Your opponent's insurance doesn't cover this.",
	},
	{
		Kind:        constants.ItemKindGhost,
		Type:        ItemTypeArrow,
		Name:        "Ghost arrow",
		Description: "Goes through walls for two seconds. Turns out walls were just a suggestion.",
	},
	{
		Kind:        constants.ItemKindBlink,
		Type:        ItemTypeArrow,
		Name:        "Blink arrow",
		Description: "Teleport wherever your arrow lands. A brilliant plan, unless you miss.",
	},
	{
		Kind:        constants.ItemKindBlackHole,
		Type:        ItemTypeArrow,
		Name:        "Black hole",
		Description: "Sucks in everything nearby. Including your hopes, your dreams, and anyone standing too close.",
	},
	{
		Kind:        constants.ItemKindRecall,
		Type:        ItemTypeArrow,
		Name:        "Recall arrow",
		Description: "Calls your arrow back through walls. Anyone in the way gets an unexpected piercing.",
	},
	{
		Kind:        constants.ItemKindFeatherBoots,
		Type:        ItemTypePlayer,
		Name:        "Feather boots",
		Description: "Extra air move and soft landings for eight seconds. Become a majestic, heavily armed pigeon.",
	},
	{
		Kind:        constants.ItemKindMagnet,
		Type:        ItemTypePlayer,
		Name:        "Magnet",
		Description: "Every arrow on the ground comes flying to you for five seconds. Finally, some attention!",
	},
	{
		Kind:        constants.ItemKindCloak,
		Type:        ItemTypePlayer,
		Name:        "Cloak",
		Description: "Invisible for six seconds. Your first shot reveals you. Stealth was fun while it lasted.",
	},
	{
		Kind:        constants.ItemKindGiant,
		Type:        ItemTypePlayer,
		Name:        "Giant",
		Description: "Double your size for eight seconds. Finally, a bigger target to miss. Land hard and send the neighbors flying.",
	},
	{
		Kind:        constants.ItemKindHotPotato,
		Type:        ItemTypePlayer,
		Name:        "Hot potato",
		Description: "Explodes in six seconds. Touch an opponent to pass it on. They'll be thrilled to return the favor.",
	},
	{
		Kind:        constants.ItemKindLowGravity,
		Type:        ItemTypeRoom,
		Name:        "Low gravity",
		Description: "Eight seconds of moon physics for everyone. Jump around! Panic! Become an airborne pincushion!",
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
