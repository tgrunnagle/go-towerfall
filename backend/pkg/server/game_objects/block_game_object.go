package game_objects

import (
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

type BlockGameObject struct {
	*BaseGameObject
	// solid is the shape that is solid, or nil if it is the one drawn (the points of the state)
	solid *geo.Polygon
}

func NewBlockGameObject(id string, points []*geo.Point) *BlockGameObject {
	base := NewBaseGameObject(id, constants.ObjectTypeBlock)
	block := &BlockGameObject{
		BaseGameObject: base,
	}
	block.SetState(constants.StateID, id)
	block.SetState(constants.StatePoints, points)
	return block
}

// NewEdgeBlockGameObject returns a block at an edge of the room, drawn as points but solid over
// solidPoints, which reach past the edge to the wrap line. Players and arrows can be past an edge,
// out of sight, until they wrap: there the wall goes on, so that none can get around it.
func NewEdgeBlockGameObject(id string, points, solidPoints []*geo.Point) *BlockGameObject {
	block := NewBlockGameObject(id, points)
	block.solid = geo.NewPolygon(solidPoints)
	return block
}

// GetBoundingShape returns the block's solid shape.
func (b *BlockGameObject) GetBoundingShape() geo.Shape {
	if b.solid != nil {
		return b.solid
	}
	points, _ := b.GetStateValue(constants.StatePoints)
	return geo.NewPolygon(points.([]*geo.Point))
}

func (b *BlockGameObject) GetProperty(key GameObjectProperty) (interface{}, bool) {
	switch key {
	case GameObjectPropertyIsSolid:
		return true, true
	default:
		return nil, false
	}
}
