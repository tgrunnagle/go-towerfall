package game_objects

import (
	"math"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

// deathCauseSpikes is the cause that a player_died event carries for a death in spikes.
const deathCauseSpikes = "spikes"

// TileGameObject is a cell of a map that does something to a player who touches it: a jump pad,
// which throws it up, or spikes, which kill it. It is not solid, so players, arrows and items pass
// through it, and it never changes, so it goes out with the blocks, in full updates only. Its state
// has the cell's top left corner, x and y, and its size, w and h, in px.
type TileGameObject struct {
	*BaseGameObject
	left, top, width, height float64
}

// NewJumpPadGameObject returns a jump pad in the cell whose top left corner is at (x, y).
func NewJumpPadGameObject(id string, x, y, width, height float64) *TileGameObject {
	return newTileGameObject(id, constants.ObjectTypeJumpPad, x, y, width, height)
}

// NewSpikesGameObject returns spikes in the cell whose top left corner is at (x, y).
func NewSpikesGameObject(id string, x, y, width, height float64) *TileGameObject {
	return newTileGameObject(id, constants.ObjectTypeSpikes, x, y, width, height)
}

func newTileGameObject(id, objectType string, x, y, width, height float64) *TileGameObject {
	tile := &TileGameObject{
		BaseGameObject: NewBaseGameObject(id, objectType),
		left:           x,
		top:            y,
		width:          width,
		height:         height,
	}
	tile.setStates(map[string]interface{}{
		constants.StateID:     id,
		constants.StateX:      x,
		constants.StateY:      y,
		constants.StateWidth:  width,
		constants.StateHeight: height,
	})
	return tile
}

// GetBoundingShape returns the tile's cell.
func (t *TileGameObject) GetBoundingShape() geo.Shape {
	return geo.NewPolygon([]*geo.Point{
		{X: t.left, Y: t.top},
		{X: t.left + t.width, Y: t.top},
		{X: t.left + t.width, Y: t.top + t.height},
		{X: t.left, Y: t.top + t.height},
	})
}

// touches reports whether a player's circle, of a radius at (x, y), overlaps the tile's cell
// without inset px on each side. A circle that only meets its edge does not.
func (t *TileGameObject) touches(x, y, radius, inset float64) bool {
	left, right := t.left+inset, t.left+t.width-inset
	top, bottom := t.top+inset, t.top+t.height-inset
	dx := math.Max(0, math.Max(left-x, x-right))
	dy := math.Max(0, math.Max(top-y, y-bottom))
	return math.Hypot(dx, dy) < radius
}

// ResolveJumpPads throws up each living player that touches a jump pad and does not move up, at
// JumpPadSpeedMetersPerSec. That counts as a landing: it gets its air moves back, and a dash
// ends. It returns the players it threw and a jump_pad_used event for each throw, with the pad's
// x and y. The room calls it right after ResolveBlackHoles, once every player has moved.
func ResolveJumpPads(roomID string, roomObjects []GameObject) ([]*PlayerGameObject, []*GameEvent) {
	pads := tilesOfType(roomObjects, constants.ObjectTypeJumpPad)
	if len(pads) == 0 {
		return nil, nil
	}
	var thrown []*PlayerGameObject
	var events []*GameEvent
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok || player.movesUp() {
			continue
		}
		pad := player.firstTouched(pads, 0)
		if pad == nil {
			continue
		}
		player.throwUp(constants.JumpPadSpeedMetersPerSec*constants.PxPerMeter, false)
		thrown = append(thrown, player)
		events = append(events, NewGameEvent(roomID, EventJumpPadUsed, map[string]interface{}{
			"objectID": player.GetID(),
			"x":        pad.left,
			"y":        pad.top,
		}, 1, player))
	}
	return thrown, events
}

// ResolveSpikes kills each living player that touches spikes, without SpikesInsetPx on each side
// of their cell, unless a shield saves it. Nobody gets a kill for that. It returns the players it
// changed and the events that raises. The room calls it after ResolveHotPotatoes, so that a player
// who dies otherwise in the tick does not die in spikes too.
func ResolveSpikes(roomID string, roomObjects []GameObject) ([]*PlayerGameObject, []*GameEvent) {
	spikes := tilesOfType(roomObjects, constants.ObjectTypeSpikes)
	if len(spikes) == 0 {
		return nil, nil
	}
	var changed []*PlayerGameObject
	var events []*GameEvent
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok || player.firstTouched(spikes, constants.SpikesInsetPx) == nil {
			continue
		}
		if _, deathEvents := player.dieAndDropArrow(roomID, "", deathCauseSpikes); len(deathEvents) > 0 {
			changed = append(changed, player)
			events = append(events, deathEvents...)
		}
	}
	return changed, events
}

// firstTouched returns the first of tiles that the player touches at its stored position, without
// inset px on each side of their cells, or nil if it touches none or is dead.
func (p *PlayerGameObject) firstTouched(tiles []*TileGameObject, inset float64) *TileGameObject {
	x, y, alive := p.Location()
	if !alive {
		return nil
	}
	radius := p.radius()
	for _, tile := range tiles {
		if tile.touches(x, y, radius, inset) {
			return tile
		}
	}
	return nil
}

// tilesOfType returns the tiles among roomObjects of an object type, in their order.
func tilesOfType(roomObjects []GameObject, objectType string) []*TileGameObject {
	var tiles []*TileGameObject
	for _, obj := range roomObjects {
		if tile, ok := obj.(*TileGameObject); ok && tile.GetObjectType() == objectType {
			tiles = append(tiles, tile)
		}
	}
	return tiles
}

// movesUp reports whether the player's stored velocity takes it up.
func (p *PlayerGameObject) movesUp() bool {
	dy, _ := p.GetStateValue(constants.StateDy)
	return dy.(float64) < 0
}
