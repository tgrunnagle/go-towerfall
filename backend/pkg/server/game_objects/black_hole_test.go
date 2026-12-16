package game_objects

import (
	"math"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

func TestBlackHolePull_SeveralHoles_AddUp(t *testing.T) {
	t.Parallel()
	const reach = constants.BlackHoleReachPx
	// The pull of one hole 100 px away, half its strength at the centre
	const half = constants.BlackHolePullPxPerSec2 / 2
	tests := []struct {
		name        string
		centers     []*geo.Point
		wantAx      float64
		wantAy      float64
		wantInReach bool
	}{
		{name: "one hole", centers: []*geo.Point{geo.NewPoint(100, 0)}, wantAx: half, wantInReach: true},
		{name: "one hole below", centers: []*geo.Point{geo.NewPoint(0, 100)}, wantAy: half, wantInReach: true},
		{
			name:    "two holes on the same side",
			centers: []*geo.Point{geo.NewPoint(100, 0), geo.NewPoint(150, 0)},
			// 100 px away and 150 px away
			wantAx:      half + constants.BlackHolePullPxPerSec2*(1-150/reach),
			wantInReach: true,
		},
		{name: "two holes opposite", centers: []*geo.Point{geo.NewPoint(100, 0), geo.NewPoint(-100, 0)}, wantInReach: true},
		{name: "one in reach, one not", centers: []*geo.Point{geo.NewPoint(-300, 0), geo.NewPoint(100, 0)}, wantAx: half, wantInReach: true},
		{name: "at a centre", centers: []*geo.Point{geo.NewPoint(0, 0)}, wantInReach: true},
		{name: "outside both", centers: []*geo.Point{geo.NewPoint(reach+1, 0), geo.NewPoint(0, -reach-1)}},
		{name: "no holes"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			ax, ay, inReach := blackHolePull(0, 0, tt.centers)
			if math.Abs(ax-tt.wantAx) > 1e-9 || math.Abs(ay-tt.wantAy) > 1e-9 || inReach != tt.wantInReach {
				t.Errorf("blackHolePull = (%v, %v, %v), want (%v, %v, %v)", ax, ay, inReach, tt.wantAx, tt.wantAy, tt.wantInReach)
			}
		})
	}
}

func TestPullTowards_SwapOrBlink_DropsPull(t *testing.T) {
	t.Parallel()
	for name, teleport := range map[string]func(p *PlayerGameObject, x, y float64){
		"without a teleport": nil,
		"after a swap": func(p *PlayerGameObject, x, y float64) {
			p.swapTo(geo.NewCircle(geo.NewPoint(x, y), constants.PlayerRadius), nil)
		},
		"after a blink": (*PlayerGameObject).blinkTo,
	} {
		swap := teleport != nil
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			player := newTestPlayer(t, clock, 5, 100, 100)
			centers := []*geo.Point{geo.NewPoint(200, 100)}
			// A pull that has built up over some ticks
			for range 10 {
				player.pullTowards(centers, nil, clock.Now())
				clock.Advance(20 * time.Millisecond)
			}
			if player.pullDx <= 0 {
				t.Fatalf("pull velocity %v after 10 ticks, want it towards the hole", player.pullDx)
			}
			if swap {
				// Still in reach where it lands
				teleport(player, 120, 100)
			}
			x, _, _ := player.Location()

			moved := player.pullTowards(centers, nil, clock.Now())

			after, _, _ := player.Location()
			if swap && (moved || after != x || player.pullDx != 0) {
				t.Errorf("after the teleport the pull moved the player from x %v to %v with pull velocity %v, want it to start from rest", x, after, player.pullDx)
			}
			if !swap && (!moved || after <= x) {
				t.Errorf("without a teleport the pull moved the player from x %v to %v, want it carried on", x, after)
			}
		})
	}
}

// newWrappingPlayer builds a player at (x, y) that wraps like a player in an 800 px room.
func newWrappingPlayer(t *testing.T, clock Clock, x, y float64) *PlayerGameObject {
	t.Helper()
	const edge = constants.RoomWrapDistancePx
	wrap := func(x, y float64) (float64, float64) {
		switch {
		case x < -edge:
			x = constants.RoomSizePixelsX + edge
		case x > constants.RoomSizePixelsX+edge:
			x = -edge
		}
		switch {
		case y < -edge:
			y = constants.RoomSizePixelsY + edge
		case y > constants.RoomSizePixelsY+edge:
			y = -edge
		}
		return x, y
	}
	player := NewPlayerGameObjectWithRespawnTime("player-1", "Player 1", "token-1",
		func() (float64, float64) { return x, y }, wrap, 5, clock)
	return player
}

func TestPullTowards_WrapAcrossBottom_CountsAsPlayersWrap(t *testing.T) {
	t.Parallel()
	for name, tt := range map[string]struct {
		committed bool
		// boots says that the player wears feather boots, with which the same air moves do not
		// commit it
		boots    bool
		lastWrap wrapWay
		// kicking says that the player is in the lock after a wall jump, which keeps its dx
		kicking bool
		// startDx is the player's own dx before the pull
		startDx float64
		// wantMoves is the air moves used after the wrap, and wantDx the player's own dx
		wantMoves int
		wantDx    float64
	}{
		"first wrap down":            {lastWrap: noWrapYet, startDx: 150, wantMoves: 0, wantDx: 150},
		"committed, first wrap down": {committed: true, lastWrap: noWrapYet, startDx: 150, wantMoves: constants.PlayerMaxJumps, wantDx: 150},
		// Ending the commitment gives dx to the keys, of which it holds none
		"committed, second wrap down ends": {committed: true, lastWrap: wrapDown, startDx: 150, wantMoves: constants.PlayerMaxJumps - 1, wantDx: 0},
		"committed and kicking, second wrap down ends": {
			committed: true, lastWrap: wrapDown, kicking: true, startDx: 150, wantMoves: constants.PlayerMaxJumps - 1, wantDx: 150,
		},
		"as many air moves with boots, second wrap down": {
			committed: true, boots: true, lastWrap: wrapDown, startDx: 150, wantMoves: constants.PlayerMaxJumps, wantDx: 150,
		},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			clock := simclock.NewManualClock()
			bottom := constants.RoomSizePixelsY + constants.RoomWrapDistancePx
			player := newWrappingPlayer(t, clock, 400, bottom-10)
			if tt.committed {
				player.SetState(constants.StateJumpCount, constants.PlayerMaxJumps)
			}
			if tt.boots {
				player.startTimedEffect(constants.ItemKindFeatherBoots, featherBootsDuration, clock.Now())
			}
			player.lastWrap = tt.lastWrap
			player.kicking = tt.kicking
			player.SetState(constants.StateDx, tt.startDx)
			// Below and to the right, so the pull carries the player down across the wrap line
			centers := []*geo.Point{geo.NewPoint(450, bottom+50)}
			for i := 0; i < 50; i++ {
				player.pullTowards(centers, nil, clock.Now())
				clock.Advance(20 * time.Millisecond)
				if _, y, _ := player.Location(); y < 0 {
					break
				}
			}
			_, y, _ := player.Location()
			if y >= 0 {
				t.Fatalf("the player is at y %v, want it wrapped to the top", y)
			}
			if player.lastWrap != wrapDown {
				t.Errorf("last wrap %v, want down", player.lastWrap)
			}
			moves, _ := player.GetStateValue(constants.StateJumpCount)
			dx, _ := player.GetStateValue(constants.StateDx)
			if moves != tt.wantMoves || dx != tt.wantDx {
				t.Errorf("air moves used %v and dx %v, want %v and %v", moves, dx, tt.wantMoves, tt.wantDx)
			}
			if player.pullDx <= 0 {
				t.Errorf("pull velocity %v across the wrap, want it still to the right", player.pullDx)
			}
		})
	}
}
