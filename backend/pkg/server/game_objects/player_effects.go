package game_objects

import (
	"maps"
	"time"

	"go-ws-server/pkg/server/constants"
)

// noEffectEnd is the end of an effect without a time limit.
const noEffectEnd = 0.0

// effects returns the player items that act on the player, each with the sim time in ms at
// which it ends, or noEffectEnd. One with a time limit stays until the first tick at or after
// its end. Never change the map: see clearEffects.
func (p *PlayerGameObject) effects() map[string]float64 {
	effects, _ := p.GetStateValue(constants.StateEffects)
	return effects.(map[string]float64)
}

// startEffect makes a player item act on the player until end, also if it does so already.
func (p *PlayerGameObject) startEffect(kind string, end float64) {
	effects := maps.Clone(p.effects())
	effects[kind] = end
	p.SetState(constants.StateEffects, effects)
}

// startTimedEffect makes a player item act on the player for duration from now on. For one
// that does so already the time starts again.
func (p *PlayerGameObject) startTimedEffect(kind string, duration time.Duration, now time.Time) {
	p.startEffect(kind, float64(now.Add(duration).UnixMilli()))
}

// endEffect ends the effect of a player item.
func (p *PlayerGameObject) endEffect(kind string) {
	effects := maps.Clone(p.effects())
	delete(effects, kind)
	p.SetState(constants.StateEffects, effects)
}

// timedEffect reports whether the player item of a kind with a time limit acts on the player
// at a time, and when it ends.
func (p *PlayerGameObject) timedEffect(kind string, at time.Time) (active bool, end time.Time) {
	endMs, exists := p.effects()[kind]
	if !exists {
		return false, time.Time{}
	}
	end = time.UnixMilli(int64(endMs))
	return at.Before(end), end
}

// expiredEffects returns the kinds of the effects that have ended by now.
func (p *PlayerGameObject) expiredEffects(now time.Time) []string {
	var expired []string
	for kind, end := range p.effects() {
		if end != noEffectEnd && float64(now.UnixMilli()) >= end {
			expired = append(expired, kind)
		}
	}
	return expired
}

// effectsAt returns the effects without those that have ended by now. Never change the map:
// see clearEffects.
func (p *PlayerGameObject) effectsAt(now time.Time) map[string]float64 {
	expired := p.expiredEffects(now)
	if len(expired) == 0 {
		return p.effects()
	}
	effects := maps.Clone(p.effects())
	for _, kind := range expired {
		delete(effects, kind)
	}
	return effects
}

// expireEffects removes the effects that have ended by now and reports whether there were any.
func (p *PlayerGameObject) expireEffects(now time.Time) bool {
	expired := p.expiredEffects(now)
	for _, kind := range expired {
		p.endEffect(kind)
	}
	return len(expired) > 0
}
