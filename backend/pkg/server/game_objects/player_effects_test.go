package game_objects

import (
	"maps"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

// Those who read the state share the stored map, so a change in place would be a data race.
func TestPlayerEffects_Change_StoresNewMap(t *testing.T) {
	t.Parallel()
	const kind = constants.ItemKindFeatherBoots
	for name, tt := range map[string]struct {
		change func(p *PlayerGameObject)
		want   map[string]float64
	}{
		"restart": {
			change: func(p *PlayerGameObject) { p.startTimedEffect(kind, 8*time.Second, time.UnixMilli(500)) },
			want:   map[string]float64{constants.ItemKindShield: noEffectEnd, kind: 8500},
		},
		"end": {
			change: func(p *PlayerGameObject) { p.endEffect(kind) },
			want:   map[string]float64{constants.ItemKindShield: noEffectEnd},
		},
		"expiry": {
			change: func(p *PlayerGameObject) { p.expireEffects(time.UnixMilli(8000)) },
			want:   map[string]float64{constants.ItemKindShield: noEffectEnd},
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 300)
			player.startEffect(constants.ItemKindShield, noEffectEnd)
			player.startTimedEffect(kind, 8*time.Second, time.UnixMilli(0))
			before := player.effects()
			content := maps.Clone(before)

			tt.change(player)

			if !maps.Equal(before, content) {
				t.Errorf("the map read before is now %v, want it unchanged, %v", before, content)
			}
			if got := player.effects(); !maps.Equal(got, tt.want) {
				t.Errorf("effects %v, want %v", got, tt.want)
			}
		})
	}
}
