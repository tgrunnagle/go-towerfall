package server

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
)

const rotationRounds = 50

// newRotationTest returns a match room with map rotation whose first round is being played on
// the default map.
func newRotationTest(t *testing.T, roundsToWin int, opts ...RoomOption) *matchTest {
	t.Helper()
	clock := simclock.NewManualClock()
	opts = append([]RoomOption{WithClock(clock), WithRounds(roundsToWin), WithMapRotation(), WithSeed(1)}, opts...)
	room, err := NewGameRoomWithTrainingConfig("room-id", "room", "PASSWORD", "ABCD", "meta/default.json", nil, nil, opts...)
	if err != nil {
		t.Fatalf("Failed to create room: %v", err)
	}
	m := &matchTest{t: t, room: room, clock: clock}
	m.join("killer")
	m.join("victim")
	m.tick(0)
	m.playRound(1)
	return m
}

// nextRound lets the killer win the round being played, where the players stand, and plays on
// to the countdown of the next round, which may be the first of the next match.
func (m *matchTest) nextRound() {
	m.t.Helper()
	m.arrows++
	victimX, victimY := playerXY(m.t, roomPlayer(m.t, m.room, "victim"))
	placeArrow(m.room, fmt.Sprintf("shot-%d", m.arrows), roomPlayer(m.t, m.room, "killer"), victimX, victimY, false)
	m.tick(0)
	m.assertDead("victim", true)
	switch m.room.match.phase {
	case types.MatchPhaseRoundOver:
		m.tick(roundOverTime)
	case types.MatchPhaseMatchOver:
		m.tick(matchOverTime)
	default:
		m.t.Fatalf("phase %s after a win, want the end of a round or match", m.room.match.phase)
	}
	if m.room.match.phase != types.MatchPhaseCountdown {
		m.t.Fatalf("phase %s, want the countdown of the next round", m.room.match.phase)
	}
}

func TestMapRotation_NewMapEachRound(t *testing.T) {
	t.Parallel()
	m := newRotationTest(t, 3)
	metadata, err := game_maps.GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}

	played := []string{m.room.currentMap().GetName()}
	matches := 1
	for range rotationRounds - 1 {
		m.nextRound()
		if m.room.match.round == 1 {
			matches++
		}
		played = append(played, m.room.currentMap().GetName())
		m.playRound(m.room.match.round)
	}

	if played[0] != "Ready player one" {
		t.Errorf("first round on %q, want the default map", played[0])
	}
	for i := 1; i < len(played); i++ {
		if played[i] == played[i-1] {
			t.Errorf("round %d is on %q again", i+1, played[i])
		}
	}
	for _, md := range metadata {
		if !slices.Contains(played, md.MapName) {
			t.Errorf("map %q never played in %d rounds: %v", md.MapName, rotationRounds, played)
		}
	}
	if matches < 2 {
		t.Errorf("%d matches played, want the first round of a later match too", matches)
	}
}

// mapGrid returns the cells of a map, true where its layout has one of the characters of solid:
// "B" for the blocks, "BC" for those and the crumbling platforms.
func mapGrid(t *testing.T, gameMap game_maps.Map, solid string) [][]bool {
	t.Helper()
	metadata, err := game_maps.GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}
	for _, md := range metadata {
		if md.MapName != gameMap.GetName() {
			continue
		}
		rows, err := md.ViewLayout()
		if err != nil {
			t.Fatal(err)
		}
		grid := make([][]bool, len(rows))
		for y, row := range rows {
			grid[y] = make([]bool, len(row))
			for x, cell := range row {
				grid[y][x] = strings.ContainsRune(solid, cell)
			}
		}
		return grid
	}
	t.Fatalf("no map named %q", gameMap.GetName())
	return nil
}

// cellsAre reports whether every cell of columns x-1 to x+1 in rows from top to bottom is a
// block (want true) or open (want false). A cell outside the grid is open.
func cellsAre(grid [][]bool, x, top, bottom int, want bool) bool {
	for y := top; y <= bottom; y++ {
		for column := x - 1; column <= x+1; column++ {
			isBlock := y >= 0 && y < len(grid) && column >= 0 && column < len(grid[y]) && grid[y][column]
			if isBlock != want {
				return false
			}
		}
	}
	return true
}

// landing returns a cell where a block three cells wide has four open rows above it, in the
// map's grid, and whether there is one. With avoid it must also be open from those rows to
// three rows below it in avoid.
func landing(grid, avoid [][]bool) (x, y int, found bool) {
	for y := 4; y < len(grid); y++ {
		for x := 1; x < len(grid[y])-1; x++ {
			if !cellsAre(grid, x, y, y, true) || !cellsAre(grid, x, y-4, y-1, false) {
				continue
			}
			if avoid != nil && !cellsAre(avoid, x, y-4, y+3, false) {
				continue
			}
			return x, y, true
		}
	}
	return 0, 0, false
}

// dropOn puts a player at rest above the top of a cell, lets it fall for a second, and returns
// where it is then.
func (m *matchTest) dropOn(id string, x, y int) float64 {
	m.t.Helper()
	player := m.placeAbove(id, x, y)
	runTicks(m.room, m.clock, time.Second)
	_, playerY := playerXY(m.t, player)
	return playerY
}

// fallsPast puts a player at rest above the top of a cell and reports whether it falls below
// that top within a second.
func (m *matchTest) fallsPast(id string, x, y int) bool {
	m.t.Helper()
	player := m.placeAbove(id, x, y)
	top := float64(y) * constants.BlockSizeUnitPixels
	for range time.Second / testTickInterval {
		m.tick(testTickInterval)
		if _, playerY := playerXY(m.t, player); playerY > top {
			return true
		}
	}
	return false
}

// placeAbove puts a player at rest three cells above the top of a cell, the middle of the three
// columns from x-1 to x+1.
func (m *matchTest) placeAbove(id string, x, y int) *game_objects.PlayerGameObject {
	m.t.Helper()
	player := roomPlayer(m.t, m.room, id)
	cell := float64(constants.BlockSizeUnitPixels)
	placePlayer(m.room, player, (float64(x)+0.5)*cell, float64(y-3)*cell)
	return player
}

func TestMapRotation_OldBlocksGone(t *testing.T) {
	t.Parallel()
	m := newRotationTest(t, MaxRoundsToWin)
	cell := float64(constants.BlockSizeUnitPixels)
	fellThrough := 0
	for range 10 {
		old := m.room.currentMap()
		oldBlocks := old.GetObjects()
		m.nextRound()
		current := m.room.currentMap()
		if current == old {
			t.Fatalf("round %d is on %q again", m.room.match.round, old.GetName())
		}

		// Every block in the room is one of the new map
		for _, object := range m.room.ObjectManager.GetAllObjects() {
			if _, isOld := oldBlocks[object.GetID()]; isOld {
				t.Errorf("block %s of %q still in the room on %q", object.GetID(), old.GetName(), current.GetName())
			}
		}
		for id := range oldBlocks {
			if object, _ := m.room.ObjectManager.GetObject(id); object != nil {
				t.Errorf("block %s of %q still found on %q", id, old.GetName(), current.GetName())
			}
		}
		for _, id := range []string{"killer", "victim"} {
			playerSpawn(t, m.room, id)
		}

		// A block of the new map stops a player
		// Not on a crumbling platform, which goes while the player rests on it
		grid, oldGrid := mapGrid(t, current, "B"), mapGrid(t, old, "B")
		x, y, found := landing(grid, nil)
		if !found {
			t.Fatalf("%q has no block to land on", current.GetName())
		}
		if got, want := m.dropOn("victim", x, y), float64(y)*cell-constants.PlayerRadius; math.Abs(got-want) > 0.5 {
			t.Errorf("on %q the player rests at y %v above the block at row %d, want %v", current.GetName(), got, y, want)
		}

		// A block of the old map does not, where the new map is open
		if x, y, found := landing(oldGrid, mapGrid(t, current, "BC")); found {
			fellThrough++
			if !m.fallsPast("victim", x, y) {
				t.Errorf("on %q the player stops above the old block at row %d of %q, want it to fall through", current.GetName(), y, old.GetName())
			}
		}
		// The drops may have outlasted the countdown
		runTicks(m.room, m.clock, roundCountdown)
		m.assertPhase(types.MatchPhasePlaying, m.room.match.round)
	}
	if fellThrough == 0 {
		t.Error("no change of map left an old block over open space to fall through")
	}
}

func TestMapRotation_DoesNotGrow(t *testing.T) {
	t.Parallel()
	m := newRotationTest(t, 3)
	for range rotationRounds {
		m.nextRound()
		m.playRound(m.room.match.round)
	}

	players := len(m.room.playerObjects())
	if got := m.room.ObjectManager.Len(); got != players {
		t.Errorf("object manager holds %d entries, want the %d players", got, players)
	}
	objects := m.room.ObjectManager.GetAllObjects()
	if want := len(m.room.currentMap().GetObjects()) + players; len(objects) != want {
		t.Errorf("room has %d objects, want %d: the map's and the players", len(objects), want)
	}
	wantSubscriptions := 0
	for _, object := range objects {
		wantSubscriptions += len(object.GetEventTypes())
	}
	if got := m.room.EventManager.SubscriptionCount(); got != wantSubscriptions {
		t.Errorf("%d event subscriptions, want %d of the map's blocks and the players", got, wantSubscriptions)
	}
}

func TestHandleCreateGame_MapRotation(t *testing.T) {
	t.Parallel()
	server := NewServer()

	tests := []struct {
		name         string
		roundsToWin  int
		mapRotation  bool
		wantError    string
		wantRotation bool
	}{
		{name: "rotation with rounds", roundsToWin: 3, mapRotation: true, wantRotation: true},
		{name: "rounds without rotation", roundsToWin: 3},
		{name: "free play", roundsToWin: 0},
		{name: "rotation without rounds", mapRotation: true, wantError: "mapRotation requires roundsToWin"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			rr := doJSON(t, server.HandleCreateGame, http.MethodPost, "/api/createGame", CreateGameHTTPRequest{
				PlayerName: "player", RoomName: "room", MapType: "keep", RoundsToWin: tt.roundsToWin, MapRotation: tt.mapRotation,
			}, nil)
			var resp CreateGameHTTPResponse
			if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
				t.Fatal(err)
			}
			if tt.wantError != "" {
				if rr.Code != http.StatusBadRequest || resp.Error != tt.wantError {
					t.Errorf("status %d, error %q, want 400 and %q", rr.Code, resp.Error, tt.wantError)
				}
				return
			}
			if rr.Code != http.StatusOK {
				t.Fatalf("status %d, want 200; body %s", rr.Code, rr.Body.String())
			}
			room := mustRoom(t, server, resp.RoomID)
			room.simLock.Lock()
			got := room.settings.MapRotation
			room.simLock.Unlock()
			if got != tt.wantRotation {
				t.Errorf("map rotation = %v, want %v", got, tt.wantRotation)
			}
			// Every room that is not a training room reads the maps when it is created, so that the
			// settings can turn map rotation on or change the map without reading a file
			if room.rotation == nil {
				t.Error("the maps of the rotation are not loaded")
			}
			if got := room.currentMap().GetTheme(); got != "castle" {
				t.Errorf("first map has theme %q, want the keep's", got)
			}
		})
	}

	t.Run("a room without rotation keeps its map for 10 rounds", func(t *testing.T) {
		t.Parallel()
		m := newMatchTest(t, 3)
		first := m.room.currentMap()
		for range 10 {
			m.nextRound()
			if got := m.room.currentMap(); got != first {
				t.Fatalf("round %d is on %q, want %q", m.room.match.round, got.GetName(), first.GetName())
			}
			m.playRound(m.room.match.round)
		}
	})
}

func TestNewGameRoom_MapRotationWithoutRounds_Fails(t *testing.T) {
	t.Parallel()
	_, err := NewGameRoom("room-id", "room", "PASSWORD", "ABCD", "meta/default.json", WithMapRotation())
	if err == nil {
		t.Fatal("room with map rotation and no rounds created, want an error")
	}
}

func TestLoadRotation_StartMap_ShippedOrNot(t *testing.T) {
	t.Parallel()
	shipped, err := game_maps.GetValidMapTypes()
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name       string
		mapType    game_maps.MapType
		wantName   string
		inRotation bool
		wantErr    string
	}{
		{name: "shipped", mapType: "meta/default.json", wantName: "Ready player one", inRotation: true},
		{name: "not shipped", mapType: "testdata/flat.json", wantName: "Flat"},
		{name: "no such file", mapType: "testdata/missing.json", wantErr: "unknown map testdata/missing.json"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			rotation, mapTypes, first, err := loadRotation(tt.mapType)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error %v, want one with %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if first.GetName() != tt.wantName {
				t.Errorf("starts on %q, want %q", first.GetName(), tt.wantName)
			}
			if !slices.Equal(mapTypes, shipped) || len(rotation) != len(shipped) {
				t.Errorf("rotation of %d maps, %v, want the shipped ones, %v", len(rotation), mapTypes, shipped)
			}
			if got := slices.Contains(rotation, first); got != tt.inRotation {
				t.Errorf("start map in the rotation = %v, want %v", got, tt.inRotation)
			}
		})
	}
}

func TestCheckOneCanvasSize_MapsDiffer_Fails(t *testing.T) {
	t.Parallel()
	small := game_maps.NewBaseMap("small", "meadow", nil, nil, 800, 600, &game_maps.Coords{})
	other := game_maps.NewBaseMap("other", "meadow", nil, nil, 800, 600, &game_maps.Coords{})
	large := game_maps.NewBaseMap("large", "meadow", nil, nil, 1000, 600, &game_maps.Coords{})
	tests := []struct {
		name    string
		maps    []game_maps.Map
		wantErr bool
	}{
		{name: "one map", maps: []game_maps.Map{small}},
		{name: "same size", maps: []game_maps.Map{small, other}},
		{name: "another width", maps: []game_maps.Map{small, other, large}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			if err := checkOneCanvasSize(tt.maps); (err != nil) != tt.wantErr {
				t.Errorf("checkOneCanvasSize() = %v, want an error: %v", err, tt.wantErr)
			}
		})
	}
}

// Joins, leaves, state reads, full updates and rejoins read the map while rounds start on
// other maps. Run with the race detector.
func TestMapRotation_ConcurrentJoins(t *testing.T) {
	t.Parallel()
	const rounds, workers = 20, 12
	m := newRotationTest(t, MaxRoundsToWin)
	room := m.room
	viewer := &ConnectedPlayer{ID: "viewer", IsSpectator: true}

	for i := range rounds {
		m.arrows++
		victimX, victimY := playerXY(t, roomPlayer(t, room, "victim"))
		placeArrow(room, fmt.Sprintf("shot-%d", m.arrows), roomPlayer(t, room, "killer"), victimX, victimY, false)
		m.tick(0)
		m.clock.Advance(matchOverTime)
		runConcurrently(workers, func(worker int) {
			switch worker % 6 {
			case 0:
				// The tick that starts the next round
				applyEvent(room, roomTick(room))
			case 1:
				// A join, as HandleJoinGame makes it, and a leave
				player, err := AddPlayerToGame(room, fmt.Sprintf("joined-%d-%d", i, worker), "PASSWORD", false)
				if err != nil {
					t.Errorf("join: %v", err)
					return
				}
				room.currentMap().GetCanvasSize()
				room.RemovePlayer(player.ID)
			case 2:
				// A state request
				room.getTimedObjectStatesFor(viewer)
			case 3:
				// A rejoin reads the theme
				room.currentMap().GetTheme()
			case 4:
				fullUpdate(room)
			case 5:
				room.ObjectManager.GetObjectIDs()
			}
		})
		if room.match.phase != types.MatchPhaseCountdown {
			t.Fatalf("phase %s, want the countdown of the next round", room.match.phase)
		}
		m.assertPlaced("killer", "victim")
		m.playRound(room.match.round)
	}
}
