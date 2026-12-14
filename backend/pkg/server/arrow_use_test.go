package server

import (
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
)

// The middle of the default map, clear of its blocks and of every spawn location.
const openX, openY = 400.0, 200.0

// joinAt adds a player to the room and puts it at (x, y).
func joinAt(t *testing.T, room *GameRoom, id string, x, y float64) *game_objects.PlayerGameObject {
	t.Helper()
	if !room.AddPlayer(id, &ConnectedPlayer{ID: id, Name: id, Token: id + "-token"}) {
		t.Fatalf("Failed to add player %s", id)
	}
	player := roomPlayer(t, room, id)
	placePlayer(room, player, x, y)
	return player
}

// placeArrow adds an arrow shot by source to the room at (x, y): one that flies to the
// right, or one that lies there.
func placeArrow(room *GameRoom, id string, source *game_objects.PlayerGameObject, x, y float64, grounded bool) {
	sourceX, _ := source.GetStateValue(constants.StateX)
	sourceY, _ := source.GetStateValue(constants.StateY)
	arrow := game_objects.NewArrowGameObject(id, source, sourceX.(float64)+100, sourceY.(float64), 0.5, room.Map.WrapPosition, room.Clock())
	arrow.SetState(constants.StateX, x)
	arrow.SetState(constants.StateY, y)
	arrow.SetState(constants.StateArrowGrounded, grounded)
	room.addObject(arrow)
}

func storedArrowCount(t *testing.T, player *game_objects.PlayerGameObject) int {
	t.Helper()
	count, _ := player.GetStateValue(constants.StateArrowCount)
	return count.(int)
}

// usableArrows counts the room's arrows that nobody has used yet, flying and grounded.
func usableArrows(room *GameRoom) (flying, grounded int) {
	for _, obj := range room.ObjectManager.GetAllObjects() {
		if obj.GetObjectType() != constants.ObjectTypeArrow {
			continue
		}
		if destroyed, exists := obj.GetStateValue(constants.StateDestroyed); exists && destroyed.(bool) {
			continue
		}
		if onGround, _ := obj.GetStateValue(constants.StateArrowGrounded); onGround.(bool) {
			grounded++
		} else {
			flying++
		}
	}
	return flying, grounded
}

// assertStats checks the kills and deaths recorded for a player.
func assertStats(t *testing.T, room *GameRoom, id string, want PlayerStats) {
	t.Helper()
	stats, exists := room.GetPlayerStats(id)
	if !exists {
		t.Fatalf("no stats for %s", id)
	}
	if *stats != want {
		t.Errorf("stats of %s = %+v, want %+v", id, *stats, want)
	}
}

// An arrow that was used leaves the room on its own next tick. A player who joined after
// the arrow was fired handles that tick after the arrow, and still finds it in the room.
func TestArrow_AlreadyTaken_HasNoEffect(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		grounded bool
		// prepare runs before the tick that uses the arrow
		prepare func(t *testing.T, room *GameRoom, joiner *game_objects.PlayerGameObject)
		// between runs before the tick after that
		between    func(room *GameRoom, joiner *game_objects.PlayerGameObject)
		wantArrows int
	}{
		{
			name:     "picked up by the joiner",
			grounded: true,
			prepare: func(_ *testing.T, _ *GameRoom, joiner *game_objects.PlayerGameObject) {
				joiner.SetState(constants.StateArrowCount, 1)
			},
			wantArrows: 2,
		},
		{
			name:     "killed another player",
			grounded: false,
			prepare: func(t *testing.T, room *GameRoom, joiner *game_objects.PlayerGameObject) {
				joinAt(t, room, "other", openX, openY)
				placePlayer(room, joiner, openX, openY+300)
			},
			between: func(room *GameRoom, joiner *game_objects.PlayerGameObject) {
				placePlayer(room, joiner, openX, openY)
			},
			wantArrows: constants.PlayerStartingArrows,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			room, clock := newManualClockRoom(t, nil)
			placeArrow(room, "arrow", roomPlayer(t, room, "killer"), openX, openY, tt.grounded)
			joiner := joinAt(t, room, "joiner", openX, openY)
			tt.prepare(t, room, joiner)

			clock.Advance(testTickInterval)
			applyEvent(room, roomTick(room))
			used, _ := room.ObjectManager.GetObject("arrow")
			if used == nil {
				t.Fatal("the arrow left the room in the first tick, want it used and still there")
			}
			if destroyed, _ := used.GetStateValue(constants.StateDestroyed); destroyed != true {
				t.Fatalf("destroyed = %v after the first tick, want the arrow used", destroyed)
			}
			if tt.between != nil {
				tt.between(room, joiner)
			}
			for tick := 1; tick <= 2; tick++ {
				if got := storedArrowCount(t, joiner); got != tt.wantArrows {
					t.Errorf("joiner has %d arrows after tick %d, want %d", got, tick, tt.wantArrows)
				}
				assertStats(t, room, "joiner", PlayerStats{})
				clock.Advance(testTickInterval)
				applyEvent(room, roomTick(room))
			}
			if obj, _ := room.ObjectManager.GetObject("arrow"); obj != nil {
				t.Error("the used arrow is still in the room")
			}
		})
	}
}

func TestPlayerTick_OneDeathPerTick(t *testing.T) {
	t.Parallel()

	type respawn struct {
		name    string
		options *TrainingOptions
		dead    bool // after the tick that kills
	}
	respawns := []respawn{
		{name: "respawn after 5 s", options: nil, dead: true},
		{name: "instant respawn", options: &TrainingOptions{Enabled: true, DisableRespawnTimer: true}, dead: false},
	}
	tests := []struct {
		name string
		// shooters are the sources of the arrows that fly into the victim, in the order
		// the arrows entered the room
		shooters   []string
		bystander  bool // a second player stands where the victim does
		wantStats  map[string]PlayerStats
		wantFlying int // arrows left in the air after the tick
	}{
		{
			name:      "two players, one arrow",
			shooters:  []string{"killer"},
			bystander: true,
			wantStats: map[string]PlayerStats{
				"victim": {Deaths: 1}, "bystander": {}, "killer": {Kills: 1}, "second": {},
			},
			wantFlying: 0,
		},
		{
			name:     "one player, two arrows",
			shooters: []string{"second", "killer"},
			wantStats: map[string]PlayerStats{
				"victim": {Deaths: 1}, "second": {Kills: 1}, "killer": {},
			},
			wantFlying: 1,
		},
	}
	for _, tt := range tests {
		for _, respawn := range respawns {
			t.Run(tt.name+", "+respawn.name, func(t *testing.T) {
				t.Parallel()
				room, clock := newManualClockRoom(t, respawn.options)
				joinAt(t, room, "second", openX, openY+300)
				victim := roomPlayer(t, room, "victim")
				placePlayer(room, victim, openX, openY)
				if tt.bystander {
					joinAt(t, room, "bystander", openX, openY)
				}
				for _, shooter := range tt.shooters {
					placeArrow(room, "arrow-"+shooter, roomPlayer(t, room, shooter), openX, openY, false)
				}

				clock.Advance(testTickInterval)
				result := applyEvent(room, roomTick(room))

				deaths := 0
				for _, event := range result.Events {
					if event.EventType == game_objects.EventPlayerDied {
						deaths++
					}
				}
				if deaths != 1 {
					t.Errorf("%d deaths in one tick, want 1", deaths)
				}
				for id, want := range tt.wantStats {
					assertStats(t, room, id, want)
				}
				if got := playerDead(t, victim); got != respawn.dead {
					t.Errorf("victim dead = %v, want %v", got, respawn.dead)
				}
				flying, dropped := usableArrows(room)
				if flying != tt.wantFlying || dropped != 1 {
					t.Errorf("%d arrows flying and %d dropped, want %d and 1", flying, dropped, tt.wantFlying)
				}
			})
		}
	}
}
