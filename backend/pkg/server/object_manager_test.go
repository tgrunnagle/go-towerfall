package server

import (
	"slices"
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
)

func objectIDs(objects []game_objects.GameObject) []string {
	ids := make([]string, 0, len(objects))
	for _, obj := range objects {
		ids = append(ids, obj.GetID())
	}
	return ids
}

func TestGameObjectManagerGetAllObjects_AddRemoveSequences_InsertionOrder(t *testing.T) {
	t.Parallel()

	type op struct {
		remove bool
		id     string
		typ    string
	}
	add := func(id string) op { return op{id: id, typ: constants.ObjectTypeArrow} }
	addPlayer := func(id string) op { return op{id: id, typ: constants.ObjectTypePlayer} }
	remove := func(id string) op { return op{remove: true, id: id} }

	tests := []struct {
		name       string
		ops        []op
		clearAfter bool
		afterClear []op
		want       []string
	}{
		{name: "adds keep insertion order", ops: []op{add("a"), add("b"), add("c")}, want: []string{"a", "b", "c"}},
		{name: "remove keeps the rest in order", ops: []op{add("a"), add("b"), add("c"), remove("b")}, want: []string{"a", "c"}},
		{name: "re-add after remove goes to the end", ops: []op{add("a"), add("b"), add("c"), remove("a"), add("a")}, want: []string{"b", "c", "a"}},
		{name: "replacing a live object keeps its place", ops: []op{add("a"), add("b"), add("a")}, want: []string{"a", "b"}},
		{name: "removing an unknown or removed object is a no-op", ops: []op{add("a"), remove("x"), remove("a"), remove("a"), add("b")}, want: []string{"b"}},
		{
			name:       "ClearNonPlayerObjects keeps players in order",
			ops:        []op{addPlayer("p1"), add("arrow1"), addPlayer("p2"), add("arrow2"), addPlayer("p3")},
			clearAfter: true,
			want:       []string{"p1", "p2", "p3"},
		},
		{
			name:       "objects added after a clear go to the end",
			ops:        []op{addPlayer("p1"), add("arrow1"), addPlayer("p2")},
			clearAfter: true,
			afterClear: []op{add("arrow1"), add("arrow2")},
			want:       []string{"p1", "p2", "arrow1", "arrow2"},
		},
	}

	apply := func(manager *GameObjectManager, ops []op) {
		for _, o := range ops {
			if o.remove {
				manager.RemoveObject(o.id)
			} else {
				manager.AddObject(game_objects.NewBaseGameObject(o.id, o.typ))
			}
		}
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			manager := NewGameObjectManager(nil)
			apply(manager, tt.ops)
			if tt.clearAfter {
				manager.ClearNonPlayerObjects()
			}
			apply(manager, tt.afterClear)

			got := manager.GetAllObjects()
			if slices.Contains(got, nil) {
				t.Fatalf("GetAllObjects() returned a nil entry: %v", got)
			}
			if ids := objectIDs(got); !slices.Equal(ids, tt.want) {
				t.Errorf("GetAllObjects() order = %v, want %v", ids, tt.want)
			}
		})
	}
}

func TestGameObjectManagerGetAllObjects_WithMap_MapObjectsFirstInBuildOrder(t *testing.T) {
	t.Parallel()

	blocks := []game_objects.GameObject{
		game_objects.NewBaseGameObject("block-z", constants.ObjectTypeBlock),
		game_objects.NewBaseGameObject("block-a", constants.ObjectTypeBlock),
		game_objects.NewBaseGameObject("block-m", constants.ObjectTypeBlock),
	}
	gameMap := game_maps.NewBaseMap("test", "meadow", blocks, []*game_maps.Coords{{X: 1, Y: 1}}, 800, 600, &game_maps.Coords{})
	if ids := objectIDs(gameMap.GetOrderedObjects()); !slices.Equal(ids, []string{"block-z", "block-a", "block-m"}) {
		t.Fatalf("GetOrderedObjects() = %v, want the order the map was built in", ids)
	}

	manager := NewGameObjectManager(gameMap)
	manager.AddObject(game_objects.NewBaseGameObject("player", constants.ObjectTypePlayer))
	manager.AddObject(game_objects.NewBaseGameObject("arrow", constants.ObjectTypeArrow))

	want := []string{"block-z", "block-a", "block-m", "player", "arrow"}
	if ids := objectIDs(manager.GetAllObjects()); !slices.Equal(ids, want) {
		t.Errorf("GetAllObjects() order = %v, want %v", ids, want)
	}
}
