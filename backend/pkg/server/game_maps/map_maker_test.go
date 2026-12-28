package game_maps

import (
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
	"go-ws-server/pkg/server/simclock"
)

// layout joins rows into layout text, one row per line.
func layout(rows ...string) string {
	return strings.Join(rows, "\n")
}

// rectFromPoints checks that points form an axis-aligned rectangle in the order
// top-left, top-right, bottom-right, bottom-left, with every coordinate a
// multiple of BlockSizeUnitPixels, and returns that rectangle in cell coordinates.
func rectFromPoints(t *testing.T, points []*geo.Point) mergedRect {
	t.Helper()
	if len(points) != 4 {
		t.Fatalf("block has %d points, want 4", len(points))
	}
	blockSize := constants.BlockSizeUnitPixels
	for _, p := range points {
		if math.Mod(p.X, blockSize) != 0 || math.Mod(p.Y, blockSize) != 0 {
			t.Fatalf("point (%v,%v) is not a multiple of %v", p.X, p.Y, blockSize)
		}
	}
	topLeft, topRight, bottomRight, bottomLeft := points[0], points[1], points[2], points[3]
	if topLeft.Y != topRight.Y || topRight.X != bottomRight.X ||
		bottomRight.Y != bottomLeft.Y || bottomLeft.X != topLeft.X {
		t.Fatalf("points %s do not form an axis-aligned rectangle", formatPoints(points))
	}
	if topLeft.X >= topRight.X || topLeft.Y >= bottomLeft.Y {
		t.Fatalf("points %s are not ordered top-left, top-right, bottom-right, bottom-left with positive size", formatPoints(points))
	}
	return mergedRect{
		X:      int(topLeft.X / blockSize),
		Y:      int(topLeft.Y / blockSize),
		Width:  int((topRight.X - topLeft.X) / blockSize),
		Height: int((bottomLeft.Y - topLeft.Y) / blockSize),
	}
}

func formatPoints(points []*geo.Point) string {
	parts := make([]string, len(points))
	for i, p := range points {
		parts[i] = "(" + formatFloat(p.X) + "," + formatFloat(p.Y) + ")"
	}
	return strings.Join(parts, " ")
}

func formatFloat(f float64) string {
	return strconv.FormatFloat(f, 'f', -1, 64)
}

// assertCoverage checks that every block cell of grid lies inside exactly one
// of rects and that no empty cell lies inside any.
func assertCoverage(t *testing.T, grid [][]bool, rects []mergedRect) {
	t.Helper()
	counts := make(map[[2]int]int)
	for _, r := range rects {
		for y := r.Y; y < r.Y+r.Height; y++ {
			for x := r.X; x < r.X+r.Width; x++ {
				if y >= len(grid) || x >= len(grid[y]) || !grid[y][x] {
					t.Errorf("rectangle %+v covers empty cell (%d,%d)", r, x, y)
				}
				counts[[2]int{x, y}]++
			}
		}
	}
	for y := range grid {
		for x := range grid[y] {
			if !grid[y][x] {
				continue
			}
			if n := counts[[2]int{x, y}]; n != 1 {
				t.Errorf("block cell (%d,%d) lies inside %d rectangles, want 1", x, y, n)
			}
		}
	}
}

// mergeCellsCases are the layouts both merge tests run: the table test checks
// the exact rectangles, and the coverage test checks the partition property.
var mergeCellsCases = []struct {
	name      string
	layout    string
	wantRects []mergedRect
	// wantCorners, when set, are the pixel corners of each rectangle in order
	wantCorners [][]*geo.Point
}{
	{
		name:      "2x2 square",
		layout:    layout("BB", "BB"),
		wantRects: []mergedRect{{X: 0, Y: 0, Width: 2, Height: 2}},
		wantCorners: [][]*geo.Point{
			{{X: 0, Y: 0}, {X: 40, Y: 0}, {X: 40, Y: 40}, {X: 0, Y: 40}},
		},
	},
	{
		name:      "row of 5",
		layout:    layout("BBBBB"),
		wantRects: []mergedRect{{X: 0, Y: 0, Width: 5, Height: 1}},
	},
	{
		name:   "L of 3",
		layout: layout("B.", "BB"),
		wantRects: []mergedRect{
			{X: 0, Y: 0, Width: 1, Height: 2},
			{X: 1, Y: 1, Width: 1, Height: 1},
		},
	},
	{
		name:   "diagonal pair",
		layout: layout("B.", ".B"),
		wantRects: []mergedRect{
			{X: 0, Y: 0, Width: 1, Height: 1},
			{X: 1, Y: 1, Width: 1, Height: 1},
		},
	},
	{
		name:   "3x3 ring",
		layout: layout("BBB", "B.B", "BBB"),
		wantRects: []mergedRect{
			{X: 0, Y: 0, Width: 3, Height: 1},
			{X: 0, Y: 1, Width: 1, Height: 2},
			{X: 2, Y: 1, Width: 1, Height: 2},
			{X: 1, Y: 2, Width: 1, Height: 1},
		},
	},
	{
		name:      "empty layout",
		layout:    layout("...", "..."),
		wantRects: []mergedRect{},
	},
	{
		name:   "rows of unequal length",
		layout: layout("BBB", "B", "BB", "....B", "BB.BB"),
		wantRects: []mergedRect{
			{X: 0, Y: 0, Width: 3, Height: 1},
			{X: 0, Y: 1, Width: 1, Height: 2},
			{X: 1, Y: 2, Width: 1, Height: 1},
			{X: 4, Y: 3, Width: 1, Height: 2},
			{X: 0, Y: 4, Width: 2, Height: 1},
			{X: 3, Y: 4, Width: 1, Height: 1},
		},
	},
	{
		name:   "spaces are empty",
		layout: layout("B B", "BBB"),
		wantRects: []mergedRect{
			{X: 0, Y: 0, Width: 1, Height: 2},
			{X: 2, Y: 0, Width: 1, Height: 2},
			{X: 1, Y: 1, Width: 1, Height: 1},
		},
	},
}

func TestMergeCells_TableDriven(t *testing.T) {
	t.Parallel()

	for _, tt := range mergeCellsCases {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got := mergeCells(parseLayout(tt.layout))
			if !reflect.DeepEqual(got, tt.wantRects) {
				t.Errorf("mergeCells() = %+v, want %+v", got, tt.wantRects)
			}
			if tt.wantCorners == nil {
				return
			}
			if len(got) != len(tt.wantCorners) {
				t.Fatalf("got %d rectangles, want %d with corners", len(got), len(tt.wantCorners))
			}
			for i, r := range got {
				if corners := rectCorners(r); !reflect.DeepEqual(corners, tt.wantCorners[i]) {
					t.Errorf("rectCorners(%+v) = %s, want %s", r, formatPoints(corners), formatPoints(tt.wantCorners[i]))
				}
			}
		})
	}
}

func TestMergeCells_CoverageMatchesGrid(t *testing.T) {
	t.Parallel()

	layouts := make(map[string]string, len(mergeCellsCases))
	for _, tc := range mergeCellsCases {
		layouts[tc.name] = tc.layout
	}
	shipped, err := filepath.Glob(filepath.Join("meta", "*_layout.txt"))
	if err != nil {
		t.Fatalf("glob shipped layouts: %v", err)
	}
	if len(shipped) == 0 {
		t.Fatal("found no shipped layouts under meta/")
	}
	for _, path := range shipped {
		data, err := os.ReadFile(path) //nolint:gosec // G304: path is a layout file globbed from this package's own meta directory
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		layouts["shipped "+filepath.Base(path)] = string(data)
	}

	for name, text := range layouts {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			grid := parseLayout(text)
			rects := mergeCells(grid)
			assertCoverage(t, grid, rects)
			for _, r := range rects {
				if got := rectFromPoints(t, rectCorners(r)); got != r {
					t.Errorf("rectCorners(%+v) describes %+v", r, got)
				}
			}
		})
	}
}

// writeMap writes a map metadata file and its layout into a temp directory and
// returns the metadata file's path.
func writeMap(t *testing.T, layoutText string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "layout.txt"), []byte(layoutText), 0o600); err != nil {
		t.Fatalf("write layout: %v", err)
	}
	metadata := `{
  "map_name": "test",
  "layout_file": "layout.txt",
  "origin_index": {"x": 0, "y": 0},
  "spawn_indices": [{"x": 0, "y": 0}],
  "view_size": {"x": 10, "y": 10}
}`
	path := filepath.Join(dir, "map.json")
	if err := os.WriteFile(path, []byte(metadata), 0o600); err != nil {
		t.Fatalf("write metadata: %v", err)
	}
	return path
}

// loadMap loads a map with CreateMapFromFile, failing the test on error.
func loadMap(t *testing.T, path string) *BaseMap {
	t.Helper()
	m, err := CreateMapFromFile(path)
	if err != nil {
		t.Fatalf("CreateMapFromFile(%s): %v", path, err)
	}
	return m
}

// blockPoints returns the points of every block in the map, in build order.
func blockPoints(t *testing.T, m *BaseMap) [][]*geo.Point {
	t.Helper()
	var blocks [][]*geo.Point
	for _, obj := range m.GetOrderedObjects() {
		if obj.GetObjectType() != constants.ObjectTypeBlock {
			continue
		}
		points, ok := obj.GetStateValue(constants.StatePoints)
		if !ok {
			t.Fatalf("block %s has no points", obj.GetID())
		}
		blocks = append(blocks, points.([]*geo.Point))
	}
	return blocks
}

// readLayoutGrid reads a layout file into a block grid, independently of
// parseLayout: one row per non-blank line, 'B' is a block, anything else is empty.
func readLayoutGrid(t *testing.T, path string) [][]bool {
	t.Helper()
	data, err := os.ReadFile(path) //nolint:gosec // G304: test helper; callers pass layout files from this package's meta directory
	if err != nil {
		t.Fatalf("read layout %s: %v", path, err)
	}
	var grid [][]bool
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimRight(line, "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		row := make([]bool, len(line))
		for i := range line {
			row[i] = line[i] == 'B'
		}
		grid = append(grid, row)
	}
	return grid
}

func TestCreateMapFromFile_SingleCell_OneBlockMatchesCellCorners(t *testing.T) {
	t.Parallel()

	m := loadMap(t, writeMap(t, layout("....", "....", "....", "..B.")))

	blocks := blockPoints(t, m)
	if len(blocks) != 1 {
		t.Fatalf("got %d blocks, want 1", len(blocks))
	}
	want := []*geo.Point{{X: 40, Y: 60}, {X: 60, Y: 60}, {X: 60, Y: 80}, {X: 40, Y: 80}}
	if !reflect.DeepEqual(blocks[0], want) {
		t.Errorf("block points = %s, want %s", formatPoints(blocks[0]), formatPoints(want))
	}
}

func TestCreateMapFromFile_SameLayout_DeterministicBlockOrder(t *testing.T) {
	t.Parallel()

	path := filepath.Join("meta", "tower_1.json")
	first := blockPoints(t, loadMap(t, path))
	second := blockPoints(t, loadMap(t, path))

	if len(first) < 2 {
		t.Fatalf("got %d blocks, want several to compare order", len(first))
	}
	if !reflect.DeepEqual(first, second) {
		t.Errorf("block points differ between loads of %s", path)
	}
}

var shippedMaps = []struct {
	file       string
	wantBlocks int
}{
	{file: "cloud_castle.json", wantBlocks: 2},
	{file: "default.json", wantBlocks: 1},
	{file: "foundry.json", wantBlocks: 9},
	{file: "hourglass.json", wantBlocks: 18},
	{file: "keep.json", wantBlocks: 12},
	{file: "sky_islands.json", wantBlocks: 9},
	{file: "switchback.json", wantBlocks: 15},
	{file: "tower_1.json", wantBlocks: 19},
}

func TestCreateMapFromFile_ShippedMaps_MergedBlockCounts(t *testing.T) {
	t.Parallel()

	for _, tt := range shippedMaps {
		t.Run(tt.file, func(t *testing.T) {
			t.Parallel()
			m := loadMap(t, filepath.Join("meta", tt.file))
			if got := len(blockPoints(t, m)); got != tt.wantBlocks {
				t.Errorf("got %d blocks, want %d", got, tt.wantBlocks)
			}
		})
	}
}

// A theme that the client does not know is drawn as its default one, so a typo
// in a map's file would go unnoticed
func TestGetAllMapsMetadata_ShippedMaps_ThemeIsKnownToClient(t *testing.T) {
	t.Parallel()
	if _, err := os.Stat("../../../../frontend"); errors.Is(err, fs.ErrNotExist) {
		t.Skip("the game client is not next to the backend")
	}
	client, err := os.ReadFile("../../../../frontend/public/RoomThemes.js")
	if err != nil {
		t.Fatal(err)
	}
	maps, err := GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}
	for _, md := range maps {
		if md.Theme == "" || !strings.Contains(string(client), "\n    "+md.Theme+": {") {
			t.Errorf("map %q has theme %q, which is not a key of ROOM_THEMES", md.MapName, md.Theme)
		}
	}
}

// A room with map rotation plays every shipped map, and its players and arrows wrap to one
// canvas, so every map must have the same size.
func TestGetAllMapsMetadata_ShippedMaps_OneCanvasSize(t *testing.T) {
	t.Parallel()
	maps, err := GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}
	if len(maps) < 2 {
		t.Fatalf("%d maps shipped, want several", len(maps))
	}
	first, err := CreateMap(maps[0].MapType)
	if err != nil {
		t.Fatal(err)
	}
	wantX, wantY := first.GetCanvasSize()
	for _, md := range maps[1:] {
		gameMap, err := CreateMap(md.MapType)
		if err != nil {
			t.Fatal(err)
		}
		if x, y := gameMap.GetCanvasSize(); x != wantX || y != wantY {
			t.Errorf("map %q is %dx%d px, but %q is %dx%d px", md.MapName, x, y, maps[0].MapName, wantX, wantY)
		}
	}
}

func TestCreateMapFromFile_ShippedMaps_SolidAreaUnchanged(t *testing.T) {
	t.Parallel()

	for _, tt := range shippedMaps {
		t.Run(tt.file, func(t *testing.T) {
			t.Parallel()
			m := loadMap(t, filepath.Join("meta", tt.file))
			layoutName := strings.TrimSuffix(tt.file, ".json") + "_layout.txt"
			grid := readLayoutGrid(t, filepath.Join("meta", layoutName))

			var rects []mergedRect
			for _, points := range blockPoints(t, m) {
				rects = append(rects, rectFromPoints(t, points))
			}
			assertCoverage(t, grid, rects)
		})
	}
}

func TestCreateMapFromFile_ShippedMaps_SpawnsAreClearAndAboveGround(t *testing.T) {
	t.Parallel()

	for _, tt := range shippedMaps {
		t.Run(tt.file, func(t *testing.T) {
			t.Parallel()
			m := loadMap(t, filepath.Join("meta", tt.file))
			blocks := blockPoints(t, m)
			for _, spawn := range m.GetRespawnLocations() {
				hasGround := false
				for _, points := range blocks {
					topLeft, bottomRight := points[0], points[2]
					// Distance from the spawn to the nearest point of the block
					dx := math.Max(0, math.Max(topLeft.X-spawn.X, spawn.X-bottomRight.X))
					dy := math.Max(0, math.Max(topLeft.Y-spawn.Y, spawn.Y-bottomRight.Y))
					if math.Hypot(dx, dy) < constants.PlayerRadius {
						t.Errorf("a player spawning at (%v,%v) overlaps block %s", spawn.X, spawn.Y, formatPoints(points))
					}
					if dx == 0 && topLeft.Y > spawn.Y {
						hasGround = true
					}
				}
				if !hasGround {
					t.Errorf("no block below spawn (%v,%v)", spawn.X, spawn.Y)
				}
			}
		})
	}
}

// Ready player one is one floor in the middle of the room, narrower than it, with two spawn
// locations over each half.
func TestCreateMapFromFile_Default_NarrowFloorInTheMiddle(t *testing.T) {
	t.Parallel()

	m := loadMap(t, filepath.Join("meta", "default.json"))
	blocks := blockPoints(t, m)
	if len(blocks) != 1 {
		t.Fatalf("got %d blocks, want one floor", len(blocks))
	}
	topLeft, bottomRight := blocks[0][0], blocks[0][2]
	if topLeft.X != 160 || topLeft.Y != 300 || bottomRight.X != 640 || bottomRight.Y != 320 {
		t.Errorf("floor from (%v,%v) to (%v,%v), want (160,300) to (640,320)", topLeft.X, topLeft.Y, bottomRight.X, bottomRight.Y)
	}
	left, right := 0, 0
	for _, spawn := range m.GetRespawnLocations() {
		switch {
		case spawn.X > topLeft.X && spawn.X < 400 && spawn.Y < topLeft.Y:
			left++
		case spawn.X > 400 && spawn.X < bottomRight.X && spawn.Y < topLeft.Y:
			right++
		}
	}
	if left != 2 || right != 2 {
		t.Errorf("%d spawn locations over the left half and %d over the right one, want 2 and 2", left, right)
	}
}

// Two players near two spawn locations of one map would leave the others of a full match to spawn
// on top of them, so every map has a location for each of four players, none within the distance
// at which a player at one occupies another.
func TestCreateMapFromFile_ShippedMaps_FourSpawnsApart(t *testing.T) {
	t.Parallel()

	for _, tt := range shippedMaps {
		t.Run(tt.file, func(t *testing.T) {
			t.Parallel()
			spawns := loadMap(t, filepath.Join("meta", tt.file)).GetRespawnLocations()
			if len(spawns) < 4 {
				t.Errorf("got %d spawn locations, want at least 4", len(spawns))
			}
			for i, a := range spawns {
				for _, b := range spawns[i+1:] {
					if math.Hypot(a.X-b.X, a.Y-b.Y) <= constants.SpawnOccupiedDistancePx {
						t.Errorf("a player at spawn (%v,%v) occupies the one at (%v,%v)", a.X, a.Y, b.X, b.Y)
					}
				}
			}
		})
	}
}

// A player leaving one edge of the view reappears at the opposite one, and a block on an edge is
// solid past it up to the wrap line. A block on only one of two opposite edges would stop that
// wrap and leave a ledge out of sight, and a crumbling platform on an edge, which does not reach
// past it, would leave a way around the wall it is part of.
func TestShippedLayouts_OppositeEdgesMatch(t *testing.T) {
	t.Parallel()

	metadata, err := GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}
	for _, md := range metadata {
		t.Run(md.MapName, func(t *testing.T) {
			t.Parallel()
			// A layout larger than the view would put blocks in the wrap area, which
			// ViewLayout crops away
			grid := readLayoutGrid(t, filepath.Join("meta", md.LayoutFile))
			if len(grid) != md.ViewSize.Y {
				t.Fatalf("layout has %d rows, want %d", len(grid), md.ViewSize.Y)
			}
			for y, row := range grid {
				if len(row) != md.ViewSize.X {
					t.Fatalf("row %d has %d cells, want %d", y, len(row), md.ViewSize.X)
				}
			}
			rows, err := md.ViewLayout()
			if err != nil {
				t.Fatal(err)
			}
			last, lastRow := md.ViewSize.X-1, md.ViewSize.Y-1
			check := func(x, y, oppositeX, oppositeY int) {
				t.Helper()
				cell, opposite := rows[y][x], rows[oppositeY][oppositeX]
				if cell == cellCrumble || opposite == cellCrumble {
					t.Errorf("a crumbling platform is on an edge at column %d or %d of row %d or %d", x, oppositeX, y, oppositeY)
				}
				if (cell == cellBlock) != (opposite == cellBlock) {
					t.Errorf("column %d of row %d and column %d of row %d are on opposite edges, but only one is a block",
						x, y, oppositeX, oppositeY)
				}
			}
			for y := range md.ViewSize.Y {
				check(0, y, last, y)
			}
			for x := range md.ViewSize.X {
				check(x, 0, x, lastRow)
			}
		})
	}
}

// A block on an edge of the canvas is drawn as its cells but is solid past each edge it touches,
// up to the wrap line; one away from the edges is solid where it is drawn.
func TestCreateMapFromFile_EdgeBlocks_SolidToWrapLine(t *testing.T) {
	t.Parallel()

	// The test map's view is 10 by 10 cells of 20 px: 200 by 200 px.
	// The wrap lines left of and above the view, and right of and below it
	const lowLine, highLine = -constants.RoomWrapDistancePx, 200 + constants.RoomWrapDistancePx
	tests := []struct {
		name        string
		rows        []string
		wantSolid   [4]float64 // left, top, right, bottom
		wantReaches bool
	}{
		{"away from the edges", []string{"..........", ".....B"}, [4]float64{100, 20, 120, 40}, false},
		{"on the left edge", []string{"..........", "B"}, [4]float64{lowLine, 20, 20, 40}, true},
		{"on the right edge", []string{"..........", ".........B"}, [4]float64{180, 20, highLine, 40}, true},
		{"on the top edge", []string{".....B"}, [4]float64{100, lowLine, 120, 20}, true},
		{"on the bottom edge", []string{".", ".", ".", ".", ".", ".", ".", ".", ".", ".....B"}, [4]float64{100, 180, 120, highLine}, true},
		{"in the top left corner", []string{"B"}, [4]float64{lowLine, lowLine, 20, 20}, true},
		{"past the bottom edge, short of the wrap line", []string{".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".....B"}, [4]float64{100, 200, 120, highLine}, true},
		{"past the bottom edge, up to the wrap line", []string{".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".", ".....B"}, [4]float64{100, 220, 120, 240}, false},
		{"in the bottom right corner", []string{".", ".", ".", ".", ".", ".", ".", ".", ".", ".........B"}, [4]float64{180, 180, highLine, highLine}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			m := loadMap(t, writeMap(t, layout(tt.rows...)))
			blocks := m.GetOrderedObjects()
			if len(blocks) != 1 {
				t.Fatalf("got %d objects, want 1 block", len(blocks))
			}
			drawn := blockPoints(t, m)[0]
			solid := blocks[0].GetBoundingShape().(*geo.Polygon).Points
			want := []*geo.Point{
				{X: tt.wantSolid[0], Y: tt.wantSolid[1]}, {X: tt.wantSolid[2], Y: tt.wantSolid[1]},
				{X: tt.wantSolid[2], Y: tt.wantSolid[3]}, {X: tt.wantSolid[0], Y: tt.wantSolid[3]},
			}
			if !reflect.DeepEqual(solid, want) {
				t.Errorf("solid shape = %s, want %s", formatPoints(solid), formatPoints(want))
			}
			if reaches := !reflect.DeepEqual(drawn, solid); reaches != tt.wantReaches {
				t.Errorf("solid shape %s differs from drawn %s: %v, want %v",
					formatPoints(solid), formatPoints(drawn), reaches, tt.wantReaches)
			}
		})
	}
}

func TestCreateMapFromFile_ConcaveCorner_PlayerStopsAtWallAndFloor(t *testing.T) {
	t.Parallel()

	// A floor (row 2) meets a wall (column 4 or 0) in a concave corner. The
	// floor's top is y=40. The player (radius 20) starts 1 px inside both, falling
	// at the speed one 20 ms tick of gravity gives it and moving into the wall. It
	// must end up flush with both.
	tests := []struct {
		name   string
		rows   []string
		startX float64
		wantX  float64
		dir    float64
	}{
		{
			// The wall's left side is x=80.
			name:   "wall on the right",
			rows:   []string{"....B", "....B", "BBBBB"},
			startX: 61.0,
			wantX:  60.0,
			dir:    1,
		},
		{
			// The wall's right side is x=20.
			name:   "wall on the left",
			rows:   []string{"B....", "B....", "BBBBB"},
			startX: 39.0,
			wantX:  40.0,
			dir:    -1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			m := loadMap(t, writeMap(t, layout(tt.rows...)))
			if got := len(blockPoints(t, m)); got != 2 {
				t.Fatalf("got %d blocks, want 2 (wall and floor)", got)
			}

			const startY, wantY = 21.0, 20.0
			clock := simclock.NewManualClock()
			player := game_objects.NewPlayerGameObject(
				"player-1",
				"Player 1",
				"token-1",
				func() (float64, float64) { return tt.startX, startY },
				func(x, y float64) (float64, float64) { return x, y },
				clock,
			)
			tick := 20 * time.Millisecond
			player.SetState(constants.StateDx, tt.dir*constants.PlayerSpeedXMetersPerSec*constants.PxPerMeter)
			player.SetState(constants.StateDy, tick.Seconds()*constants.PlayerGravityMetersPerSec2*constants.PxPerMeter)

			clock.Advance(tick)
			roomObjects := append(append([]game_objects.GameObject(nil), m.GetOrderedObjects()...), player)
			player.Handle(game_objects.NewGameEvent("room-1", game_objects.EventGameTick, nil, 1, nil), roomObjects)

			stateFloat := func(key string) float64 {
				t.Helper()
				value, ok := player.GetStateValue(key)
				if !ok {
					t.Fatalf("player has no %q state", key)
				}
				return value.(float64)
			}
			if x := stateFloat(constants.StateX); math.Abs(x-tt.wantX) > 1e-6 {
				t.Errorf("x = %v, want %v (stopped at the wall)", x, tt.wantX)
			}
			if dx := stateFloat(constants.StateDx); dx != 0 {
				t.Errorf("dx = %v, want 0 (stopped at the wall)", dx)
			}
			if dy := stateFloat(constants.StateDy); dy != 0 {
				t.Errorf("dy = %v, want 0 (landed on the floor)", dy)
			}
			if y := stateFloat(constants.StateY); math.Abs(y-wantY) > 1e-6 {
				t.Errorf("y = %v, want %v (held on the floor)", y, wantY)
			}
		})
	}
}

func TestViewLayout_ShippedMaps_MatchesLayoutFile(t *testing.T) {
	t.Parallel()
	maps, err := GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}
	for _, md := range maps {
		t.Run(md.MapName, func(t *testing.T) {
			t.Parallel()
			rows, err := md.ViewLayout()
			if err != nil {
				t.Fatal(err)
			}
			grid := readLayoutGrid(t, filepath.Join("meta", md.LayoutFile))
			if len(rows) != md.ViewSize.Y {
				t.Fatalf("got %d rows, want %d", len(rows), md.ViewSize.Y)
			}
			for y, row := range rows {
				if len(row) != md.ViewSize.X {
					t.Fatalf("row %d has %d cells, want %d", y, len(row), md.ViewSize.X)
				}
				for x := range row {
					if want := grid[y][x]; (row[x] == 'B') != want {
						t.Errorf("cell (%d, %d) = %q, want block %v", x, y, row[x], want)
					}
					if want := layoutChar(t, md.LayoutFile, x, y); (want == 'J' || want == 'S' || want == 'C') && row[x] != want {
						t.Errorf("cell (%d, %d) = %q, want %q", x, y, row[x], want)
					}
				}
			}
		})
	}
}

// The view starts at the origin, and past the layout's edge it is open space
func TestViewLayout_OriginAndSize_CropsAndPads(t *testing.T) {
	t.Parallel()
	// keep_layout.txt starts with three open rows, then "...BB..."
	md := &MapMetadata{
		LayoutFile: "keep_layout.txt",
		Origin:     LayoutIndex{X: 2, Y: 3},
		ViewSize:   ViewSize{X: 4, Y: 2},
	}
	rows, err := md.ViewLayout()
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{".BB.", ".BB."}; !reflect.DeepEqual(rows, want) {
		t.Errorf("got %q, want %q", rows, want)
	}

	md.Origin = LayoutIndex{X: 38, Y: 29}
	rows, err = md.ViewLayout()
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"....", "...."}; !reflect.DeepEqual(rows, want) {
		t.Errorf("past the edge: got %q, want %q", rows, want)
	}
}

// layoutChar returns the character of a cell of a layout file in this package's meta directory,
// or '.' past the end of its row.
func layoutChar(t *testing.T, layoutFile string, x, y int) byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("meta", layoutFile)) //nolint:gosec // G304: test helper; callers pass layout files from this package's meta directory
	if err != nil {
		t.Fatal(err)
	}
	rows := layoutRows(string(data))
	if y >= len(rows) || x >= len(rows[y]) {
		return '.'
	}
	return rows[y][x]
}

// tilesOf returns the jump pads and spikes of a map, in build order, as the x, y, w and h of
// their states, by object type.
func tilesOf(m *BaseMap) map[string][][4]float64 {
	tiles := map[string][][4]float64{}
	for _, obj := range m.GetOrderedObjects() {
		objectType := obj.GetObjectType()
		if objectType != constants.ObjectTypeJumpPad && objectType != constants.ObjectTypeSpikes {
			continue
		}
		state := obj.GetState()
		tiles[objectType] = append(tiles[objectType], [4]float64{
			state[constants.StateX].(float64), state[constants.StateY].(float64),
			state[constants.StateWidth].(float64), state[constants.StateHeight].(float64),
		})
	}
	return tiles
}

// Each 'J' is a jump pad and each 'S' spikes, a cell of its own, not solid, after the blocks
func TestCreateMapFromFile_PadsAndSpikes_OneObjectPerCell(t *testing.T) {
	t.Parallel()

	m := loadMap(t, writeMap(t, layout("J.S.", ".JSS", "BBBB")))

	want := map[string][][4]float64{
		constants.ObjectTypeJumpPad: {{0, 0, 20, 20}, {20, 20, 20, 20}},
		constants.ObjectTypeSpikes:  {{40, 0, 20, 20}, {40, 20, 20, 20}, {60, 20, 20, 20}},
	}
	if got := tilesOf(m); !reflect.DeepEqual(got, want) {
		t.Errorf("tiles %v, want %v", got, want)
	}
	objects := m.GetOrderedObjects()
	if len(objects) != 6 || objects[0].GetObjectType() != constants.ObjectTypeBlock {
		t.Fatalf("got %d objects, the first a %s, want the block first and then 5 tiles", len(objects), objects[0].GetObjectType())
	}
	for _, obj := range objects[1:] {
		if solid, exists := obj.GetProperty(game_objects.GameObjectPropertyIsSolid); exists && solid.(bool) {
			t.Errorf("a %s is solid", obj.GetObjectType())
		}
		if events := obj.GetEventTypes(); len(events) != 0 {
			t.Errorf("a %s handles %v, want no events: it never changes", obj.GetObjectType(), events)
		}
	}
	if got := len(blockPoints(t, m)); got != 1 {
		t.Errorf("got %d blocks, want 1: pads and spikes are not blocks", got)
	}
}

// The view of a layout has its pads, spikes and crumbling platforms, and any other character is
// open space
func TestViewLayout_PadsAndSpikes_Kept(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "layout.txt"), []byte(layout("J.S?C", "BBxBC")), 0o600); err != nil {
		t.Fatal(err)
	}
	meta, err := metaDir()
	if err != nil {
		t.Fatal(err)
	}
	relative, err := filepath.Rel(meta, filepath.Join(dir, "layout.txt"))
	if err != nil {
		t.Skipf("the temp directory has no path relative to meta: %v", err)
	}
	md := &MapMetadata{LayoutFile: relative, ViewSize: ViewSize{X: 5, Y: 2}}
	rows, err := md.ViewLayout()
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"J.S.C", "BB.BC"}; !reflect.DeepEqual(rows, want) {
		t.Errorf("got %q, want %q", rows, want)
	}
}

// A player that falls straight down from a spawn location lands on a block, and touches neither
// a jump pad nor spikes on the way: the room's first moments would throw or kill it.
func TestCreateMapFromFile_ShippedMaps_FallFromSpawnMissesPadsAndSpikes(t *testing.T) {
	t.Parallel()

	maps, err := GetAllMapsMetadata()
	if err != nil {
		t.Fatal(err)
	}
	for _, md := range maps {
		t.Run(md.MapName, func(t *testing.T) {
			t.Parallel()
			m, err := CreateMap(md.MapType)
			if err != nil {
				t.Fatal(err)
			}
			for _, spawn := range m.GetRespawnLocations() {
				// The top of the first block under the player's circle
				landY := math.Inf(1)
				for _, points := range blockPoints(t, m) {
					topLeft, bottomRight := points[0], points[2]
					if topLeft.X < spawn.X+constants.PlayerRadius && bottomRight.X > spawn.X-constants.PlayerRadius && topLeft.Y >= spawn.Y {
						landY = math.Min(landY, topLeft.Y)
					}
				}
				if math.IsInf(landY, 1) {
					t.Errorf("nothing under spawn (%v,%v)", spawn.X, spawn.Y)
					continue
				}
				// The player's circle sweeps a column from the spawn down to where it rests
				for objectType, tiles := range tilesOf(m) {
					for _, tile := range tiles {
						apartX := math.Max(tile[0]-spawn.X, spawn.X-(tile[0]+tile[2]))
						if apartX < constants.PlayerRadius && tile[1]+tile[3] > spawn.Y-constants.PlayerRadius && tile[1] < landY {
							t.Errorf("a player falling from spawn (%v,%v) to y=%v passes the %s at (%v,%v)",
								spawn.X, spawn.Y, landY, objectType, tile[0], tile[1])
						}
					}
				}
			}
		})
	}
}

// crumblesOf returns the crumbling platforms of a map, in build order, as their pts.
func crumblesOf(m *BaseMap) [][]*geo.Point {
	var crumbles [][]*geo.Point
	for _, obj := range m.GetOrderedObjects() {
		if obj.GetObjectType() == constants.ObjectTypeCrumble {
			points, _ := obj.GetStateValue(constants.StatePoints)
			crumbles = append(crumbles, points.([]*geo.Point))
		}
	}
	return crumbles
}

func TestCreateMapFromFile_CrumblingPlatforms(t *testing.T) {
	t.Parallel()

	t.Run("each run of C in a row is one solid platform, after the blocks and tiles", func(t *testing.T) {
		t.Parallel()
		m := loadMap(t, writeMap(t, layout("CCCC.CCCCC", "..J.CCCC..", "BBBBBBBBBB")))
		want := [][]*geo.Point{
			{{X: 0, Y: 0}, {X: 80, Y: 0}, {X: 80, Y: 20}, {X: 0, Y: 20}},
			{{X: 100, Y: 0}, {X: 200, Y: 0}, {X: 200, Y: 20}, {X: 100, Y: 20}},
			{{X: 80, Y: 20}, {X: 160, Y: 20}, {X: 160, Y: 40}, {X: 80, Y: 40}},
		}
		if got := crumblesOf(m); !reflect.DeepEqual(got, want) {
			t.Errorf("crumbling platforms %v, want %v", got, want)
		}
		objects := m.GetOrderedObjects()
		var types []string
		for _, obj := range objects {
			types = append(types, obj.GetObjectType())
		}
		wantTypes := []string{constants.ObjectTypeBlock, constants.ObjectTypeJumpPad,
			constants.ObjectTypeCrumble, constants.ObjectTypeCrumble, constants.ObjectTypeCrumble}
		if !reflect.DeepEqual(types, wantTypes) {
			t.Errorf("objects %v, want %v", types, wantTypes)
		}
		for _, obj := range objects[2:] {
			if solid, exists := obj.GetProperty(game_objects.GameObjectPropertyIsSolid); !exists || !solid.(bool) {
				t.Error("a crumbling platform is not solid")
			}
			state := obj.GetState()
			if state[constants.StateGone] != false || state[constants.StateGoesMs] != int64(0) {
				t.Errorf("a new crumbling platform has %v, want it in place and not set off", state)
			}
		}
	})

	t.Run("a run of 3 cells is refused", func(t *testing.T) {
		t.Parallel()
		for _, rows := range [][]string{{"CCC.", "BBBB"}, {"CCCC.CCC", "BBBBBBBB"}, {"....", ".C..", "BBBB"}} {
			if _, err := CreateMapFromFile(writeMap(t, layout(rows...))); err == nil {
				t.Errorf("layout %q loads, want an error", rows)
			}
		}
	})

	t.Run("no shipped map has a spawn location straight above one", func(t *testing.T) {
		t.Parallel()
		maps, err := GetAllMapsMetadata()
		if err != nil {
			t.Fatal(err)
		}
		found := 0
		for _, md := range maps {
			m, err := CreateMap(md.MapType)
			if err != nil {
				t.Fatal(err)
			}
			for _, points := range crumblesOf(m) {
				found++
				topLeft, bottomRight := points[0], points[2]
				for _, spawn := range m.GetRespawnLocations() {
					// The column a player's circle sweeps as it falls from the spawn
					if topLeft.X < spawn.X+constants.PlayerRadius && bottomRight.X > spawn.X-constants.PlayerRadius && topLeft.Y >= spawn.Y {
						t.Errorf("map %q: spawn (%v,%v) is above the crumbling platform %s", md.MapName, spawn.X, spawn.Y, formatPoints(points))
					}
				}
			}
		}
		if found == 0 {
			t.Error("no shipped map has a crumbling platform")
		}
	})
}
