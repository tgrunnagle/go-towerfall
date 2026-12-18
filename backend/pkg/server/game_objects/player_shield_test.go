package game_objects

import (
	"maps"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/simclock"
)

func TestPlayerGameObject_GiveShield_LeavesOneShield(t *testing.T) {
	t.Parallel()
	const boots = constants.ItemKindFeatherBoots
	tests := []struct {
		name  string
		setUp func(p *PlayerGameObject)
		want  map[string]float64
	}{
		{
			name:  "without a shield",
			setUp: func(*PlayerGameObject) {},
			want:  map[string]float64{constants.ItemKindShield: noEffectEnd},
		},
		{
			name:  "given one before",
			setUp: func(p *PlayerGameObject) { p.GiveShield() },
			want:  map[string]float64{constants.ItemKindShield: noEffectEnd},
		},
		{
			name: "with a shield it took",
			setUp: func(p *PlayerGameObject) {
				item := NewItemGameObject("item", constants.ItemKindShield, 0, 0)
				if p.takeItem("room", item, time.UnixMilli(0)) == nil {
					t.Fatal("the player did not take the shield")
				}
			},
			want: map[string]float64{constants.ItemKindShield: noEffectEnd},
		},
		{
			name:  "with another item acting on it",
			setUp: func(p *PlayerGameObject) { p.startTimedEffect(boots, 8*time.Second, time.UnixMilli(0)) },
			want:  map[string]float64{constants.ItemKindShield: noEffectEnd, boots: 8000},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			player := newTestPlayer(t, simclock.NewManualClock(), constants.PlayerRespawnTimeSec, 400, 300)
			tt.setUp(player)

			player.GiveShield()

			if got := player.effects(); !maps.Equal(got, tt.want) {
				t.Errorf("effects %v, want %v", got, tt.want)
			}
		})
	}
}
