package server

import (
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"

	"github.com/google/uuid"
)

// MaxItemDropIntervalSec is the longest wait for the next item a room can ask for.
const MaxItemDropIntervalSec = 60

// defaultItemDropInterval is the wait for the next item in a room that does not set its own.
const defaultItemDropInterval = time.Duration(constants.ItemDropIntervalSec * float64(time.Second))

// itemDrops is which items appear in a room with item drops, and when. It is guarded by simLock.
type itemDrops struct {
	// kinds are the kinds that drop, at least one
	kinds []string
	// interval is how long after the start of the room, or after the last item was taken,
	// the next item appears
	interval time.Duration
	// last is the kind of the last item that appeared, or "". It outlives a restart
	last string
	// item is the one that lies in the room, or nil
	item *game_objects.ItemGameObject
	// nextAt is the sim time at which the next item appears, while none lies in the room
	nextAt time.Time
}

// newItemDrops returns item drops of the given kinds, or of every kind if none is given, that
// start the wait for the first item at now. An interval of 0 is the default one.
func newItemDrops(kinds []string, interval time.Duration, now time.Time) *itemDrops {
	if len(kinds) == 0 {
		for _, k := range game_objects.ItemKinds() {
			kinds = append(kinds, k.Kind)
		}
	}
	if interval == 0 {
		interval = defaultItemDropInterval
	}
	d := &itemDrops{kinds: kinds, interval: interval}
	d.restart(now)
	return d
}

// restart forgets the item in the room and starts the wait for the next one at now.
func (d *itemDrops) restart(now time.Time) {
	d.item = nil
	d.nextAt = now.Add(d.interval)
}

// nextKind draws the kind of the next item, each equally likely, but never the last one
// again if there is another.
func (d *itemDrops) nextKind(random *lockedRand) string {
	candidates := make([]string, 0, len(d.kinds))
	for _, kind := range d.kinds {
		if kind != d.last || len(d.kinds) == 1 {
			candidates = append(candidates, kind)
		}
	}
	d.last = candidates[random.Intn(len(candidates))]
	return d.last
}

// nextItemDrop returns the event that puts an item into the room if one is due, and nil
// otherwise. Once the lava has begun to rise in a round, none is due until the next one. The room
// calls it at the end of each game tick, holding simLock.
func (r *GameRoom) nextItemDrop() *game_objects.GameEvent {
	if r.itemDrops == nil {
		return nil
	}
	now := r.clock.Now()
	if r.itemDrops.item != nil {
		if r.itemDrops.item.Taken() {
			r.itemDrops.restart(now)
		}
		return nil
	}
	if now.Before(r.itemDrops.nextAt) || (r.match != nil && r.match.lavaRose) {
		return nil
	}

	x, y := r.spawnLocation(r.livingPlayerPositions(""))
	item := game_objects.NewItemGameObject(uuid.New().String(), r.itemDrops.nextKind(r.spawnRand), x, y)
	r.itemDrops.item = item
	return game_objects.NewGameEvent(
		r.ID,
		game_objects.EventObjectCreated,
		map[string]interface{}{
			"type":   constants.ObjectTypeItem,
			"object": item,
		},
		1,
		item,
	)
}
