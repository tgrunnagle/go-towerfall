package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// hotPotatoFuse is how long after it was taken a hot potato explodes.
	hotPotatoFuse = time.Duration(constants.HotPotatoFuseSec * float64(time.Second))
	// hotPotatoReturnDelay is how long nobody can give a hot potato back to a player that passed
	// one on.
	hotPotatoReturnDelay = time.Duration(constants.HotPotatoReturnDelaySec * float64(time.Second))
)

// hotPotato is a hot potato that a player holds.
type hotPotato struct {
	// fuseEnd is when it explodes. It has whole milliseconds, like the end in the player's effects
	fuseEnd time.Time
	// passer is the player who last passed it on, or nil if nobody did
	passer *PlayerGameObject
}

// ResolveHotPotatoes sets off the hot potatoes whose fuse has burnt down, and passes each of the
// others on to the nearest player that its holder touches. It returns the players it changed and
// the events that raises. The room calls it after ResolveStomps and ResolveBlasts, so that a
// player who dies in either is not given one, and does not pass one on.
func ResolveHotPotatoes(roomID string, roomObjects []GameObject) ([]GameObject, []*GameEvent) {
	var changed []GameObject
	var events []*GameEvent
	var holders []*PlayerGameObject
	for _, obj := range roomObjects {
		player, ok := obj.(*PlayerGameObject)
		if !ok {
			continue
		}
		burnt, holds := player.takeBurntPotato()
		if burnt == nil {
			if holds {
				holders = append(holders, player)
			}
			continue
		}
		killer := burnt.passer
		if killer == nil {
			killer = player
		}
		x, y, _ := player.Location()
		// Without a source: the place of a blast is no secret, also if its holder is cloaked and
		// a shield saves it
		blasted, blastEvents := blast(roomID, roomObjects, geo.NewPoint(x, y), killer.GetID(), killer, nil)
		changed = append(append(changed, player), blasted...)
		events = append(events, blastEvents...)
	}

	// The holders from before anybody passes one on: each potato moves once per tick
	for _, holder := range holders {
		receiver := holder.potatoReceiver(roomObjects)
		if receiver == nil {
			continue
		}
		// A blast above can have killed the holder, which then has no potato, also if it has
		// respawned already
		if potato := holder.passPotato(); potato != nil {
			receiver.receivePotato(potato)
			changed = append(changed, holder, receiver)
		}
	}
	return changed, events
}

// startHotPotato gives the player a hot potato, whose fuse burns from now on. The caller must
// hold eventMutex.
func (p *PlayerGameObject) startHotPotato(now time.Time) {
	p.holdPotato(&hotPotato{fuseEnd: time.UnixMilli(now.Add(hotPotatoFuse).UnixMilli())})
}

// holdPotato makes the player the holder of a hot potato. The caller must hold eventMutex.
func (p *PlayerGameObject) holdPotato(potato *hotPotato) {
	p.potato = potato
	p.startEffect(constants.ItemKindHotPotato, float64(potato.fuseEnd.UnixMilli()))
}

// takeBurntPotato takes the player's hot potato away and returns it if its fuse has burnt down.
// Otherwise it returns nil, and whether the player holds one.
func (p *PlayerGameObject) takeBurntPotato() (burnt *hotPotato, holds bool) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	if p.potato == nil || p.clock.Now().Before(p.potato.fuseEnd) {
		return nil, p.potato != nil
	}
	burnt = p.potato
	p.dropPotato()
	return burnt, false
}

// dropPotato takes the player's hot potato away. The caller must hold eventMutex.
func (p *PlayerGameObject) dropPotato() {
	p.potato = nil
	p.endEffect(constants.ItemKindHotPotato)
}

// potatoReceiver returns the nearest player that the player touches and that can be given a hot
// potato, or nil. Nobody gives one to a teammate. It is nil too if the player does not live any
// more, as after a blast.
func (p *PlayerGameObject) potatoReceiver(roomObjects []GameObject) *PlayerGameObject {
	x, y, alive := p.Location()
	if !alive {
		return nil
	}
	var nearest *PlayerGameObject
	least := math.Inf(1)
	for _, obj := range roomObjects {
		other, ok := obj.(*PlayerGameObject)
		if !ok || other == p || !CanHarm(p, other) {
			continue
		}
		otherX, otherY, otherAlive := other.Location()
		// How far apart the circles of the two are, which a giant's is bigger for. Below 0 they touch
		gap := math.Hypot(otherX-x, otherY-y) - p.radius() - other.radius()
		if !otherAlive || gap >= 0 || gap >= least || !other.canReceivePotato() {
			continue
		}
		nearest, least = other, gap
	}
	return nearest
}

// canReceivePotato reports whether the player can be given a hot potato: it holds none, and has
// not passed one on just now.
func (p *PlayerGameObject) canReceivePotato() bool {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	return p.potato == nil && !p.clock.Now().Before(p.potatoSafeUntil)
}

// passPotato takes the player's hot potato away and returns the one to give to the receiver: it
// has the same fuse end, and the player as its passer. It returns nil if the player holds none.
func (p *PlayerGameObject) passPotato() *hotPotato {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	if p.potato == nil {
		return nil
	}
	passed := &hotPotato{fuseEnd: p.potato.fuseEnd, passer: p}
	p.dropPotato()
	p.potatoSafeUntil = p.clock.Now().Add(hotPotatoReturnDelay)
	return passed
}

// receivePotato gives the player a hot potato that another one passed on.
func (p *PlayerGameObject) receivePotato(potato *hotPotato) {
	p.eventMutex.Lock()
	defer p.eventMutex.Unlock()

	p.holdPotato(potato)
}
