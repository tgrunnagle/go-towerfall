package server

import (
	"slices"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"

	"github.com/google/uuid"
)

// MaxItemDropIntervalSec is the longest wait for the next item a room can ask for.
const MaxItemDropIntervalSec = 60

// defaultItemDropInterval is the wait for the next item in a room that does not set its own.
const defaultItemDropInterval = time.Duration(constants.ItemDropIntervalSec * float64(time.Second))

// itemVoteCandidates is how many kinds an item vote is about at most.
const itemVoteCandidates = 3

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
	// candidates are the kinds the item vote on the next item is about, or nil while there is
	// no vote
	candidates []string
	// votes maps the ID of each player that has voted on the next item to its kind
	votes map[string]string
}

// newItemDrops returns item drops of the given kinds, or of every kind if none is given, that
// start the wait for the first item at now. An interval of 0 is the default one.
func newItemDrops(kinds []string, interval time.Duration, now time.Time) *itemDrops {
	d := &itemDrops{}
	d.setKinds(kinds, interval)
	d.restart(now)
	return d
}

// setKinds makes the next items of the given kinds, or of every kind if none is given, and
// sets the wait for each later one. An interval of 0 is the default one. The running wait stays
// as it is.
func (d *itemDrops) setKinds(kinds []string, interval time.Duration) {
	if len(kinds) == 0 {
		for _, k := range game_objects.ItemKinds() {
			kinds = append(kinds, k.Kind)
		}
	}
	if interval == 0 {
		interval = defaultItemDropInterval
	}
	d.kinds, d.interval = kinds, interval
}

// restart forgets the item in the room and the vote on the next one, and starts the wait for
// the next one at now.
func (d *itemDrops) restart(now time.Time) {
	d.item = nil
	d.nextAt = now.Add(d.interval)
	d.candidates, d.votes = nil, nil
}

// openVote draws the candidates of an item vote on the next item: up to itemVoteCandidates
// different kinds, never the last one. With fewer than two there is no vote.
func (d *itemDrops) openVote(random *lockedRand) {
	pool := slices.DeleteFunc(slices.Clone(d.kinds), func(kind string) bool { return kind == d.last })
	if len(pool) < 2 {
		return
	}
	// The first ones of a partial shuffle
	n := min(itemVoteCandidates, len(pool))
	for i := range n {
		j := i + random.Intn(len(pool)-i)
		pool[i], pool[j] = pool[j], pool[i]
	}
	d.candidates = pool[:n:n]
	d.votes = make(map[string]string)
}

// nextKind returns the kind of the next item and ends the vote on it. With a vote it is the
// candidate with the most votes, drawn among those that lead in a tie and among all of them
// without votes. Without one it is drawn from every kind, each equally likely, but never the
// last one again if there is another.
func (d *itemDrops) nextKind(random *lockedRand) string {
	pool := d.unvotedPool()
	if len(d.candidates) > 0 {
		pool = d.leaders()
	}
	d.last = pool[random.Intn(len(pool))]
	d.candidates, d.votes = nil, nil
	return d.last
}

// leaders returns the candidates with the most votes: every candidate without votes.
func (d *itemDrops) leaders() []string {
	counts := make(map[string]int, len(d.candidates))
	for _, kind := range d.votes {
		counts[kind]++
	}
	most := 0
	for _, kind := range d.candidates {
		most = max(most, counts[kind])
	}
	return slices.DeleteFunc(slices.Clone(d.candidates), func(kind string) bool { return counts[kind] < most })
}

// unvotedPool returns the kinds the next item is drawn from without a vote: every kind but the
// last one, unless there is no other.
func (d *itemDrops) unvotedPool() []string {
	if len(d.kinds) == 1 {
		return d.kinds
	}
	return slices.DeleteFunc(slices.Clone(d.kinds), func(kind string) bool { return kind == d.last })
}

// forget drops the vote of a player, as when it leaves the room.
func (d *itemDrops) forget(playerID string) {
	delete(d.votes, playerID)
}

// restartItemDrops forgets the item in the room and starts the wait for the next one at now,
// with a vote on it if there is one. With item_vote off there is none, and the next item's kind is
// drawn as in free play. The caller must hold simLock.
func (r *GameRoom) restartItemDrops(now time.Time) {
	r.itemDrops.restart(now)
	if !r.featureOff(FeatureItemVote) && r.itemVoteFits() {
		r.itemDrops.openVote(r.spawnRand)
	}
}

// itemVoteFits reports whether the next item can have a vote: in a match room, if it is due
// while the current or next round is played, and with sudden death before the lava begins to
// rise, since it never drops after that. The caller must hold simLock.
func (r *GameRoom) itemVoteFits() bool {
	m := r.match
	if m == nil {
		return false
	}
	var playingAt time.Time
	switch m.phase {
	case types.MatchPhaseCountdown:
		playingAt = m.phaseStart.Add(roundCountdown)
	case types.MatchPhasePlaying:
		playingAt = m.phaseStart
	default:
		return false
	}
	dueAt := r.itemDrops.nextAt
	if m.suddenDeath && !dueAt.Before(playingAt.Add(lavaDelay)) {
		return false
	}
	return !dueAt.After(playingAt.Add(roundTimeLimit))
}

// itemDropsOn reports whether items drop in the room now, by its settings. The caller must hold
// simLock.
func (r *GameRoom) itemDropsOn() bool {
	return r.itemDrops != nil && r.settings != nil && r.settings.ItemDrops
}

// nextItemDrop returns the event that puts an item into the room if one is due, and nil
// otherwise. Once the lava has begun to rise in a round, none is due until the next one, in a
// stepped room until its next reset, and none
// is due while a match is paused, which has no end time. With items off, an item that lies in the
// room stays until it is taken, and none is due. The room calls it at the end of each game tick,
// holding simLock.
func (r *GameRoom) nextItemDrop() *game_objects.GameEvent {
	if r.itemDrops == nil {
		return nil
	}
	now := r.clock.Now()
	if r.itemDrops.item != nil {
		if r.itemDrops.item.Taken() {
			if r.itemDropsOn() {
				r.restartItemDrops(now)
			} else {
				r.itemDrops.item = nil
			}
		}
		return nil
	}
	paused := r.match != nil && r.match.phase == types.MatchPhasePaused
	if !r.itemDropsOn() || paused || now.Before(r.itemDrops.nextAt) || r.lavaHasRisen() {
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

// castItemVote sets the vote of a player on the next item to kind, in place of any it cast
// before, and reports whether it did. It does nothing unless the room has a vote on the next
// item, the match is in playing, the player is dead and neither a spectator nor a bot, and kind
// is a candidate.
func (r *GameRoom) castItemVote(playerID, kind string) bool {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	d := r.openItemVote()
	if d == nil || !slices.Contains(d.candidates, kind) {
		return false
	}
	player, exists := r.GetPlayer(playerID)
	if !exists || player.IsSpectator || player.IsBot {
		return false
	}
	obj, _ := r.ObjectManager.GetObject(playerID)
	object, ok := obj.(*game_objects.PlayerGameObject)
	if !ok {
		return false
	}
	if _, _, alive := object.Location(); alive {
		return false
	}
	d.votes[playerID] = kind
	return true
}

// itemVoteInfo returns the vote on the next item that goes into an update, or nil while there
// is none: it is open only in playing. The caller must hold simLock.
func (r *GameRoom) itemVoteInfo() *types.ItemVoteInfo {
	d := r.openItemVote()
	if d == nil {
		return nil
	}
	return &types.ItemVoteInfo{Kinds: slices.Clone(d.candidates), EndMs: d.nextAt.UnixMilli()}
}

// openItemVote returns the room's item drops while a vote on the next item is open, which is
// only in playing and while items drop, and nil otherwise. The caller must hold simLock.
func (r *GameRoom) openItemVote() *itemDrops {
	d := r.itemDrops
	if !r.itemDropsOn() || len(d.candidates) == 0 || r.match == nil || r.match.phase != types.MatchPhasePlaying {
		return nil
	}
	return d
}
