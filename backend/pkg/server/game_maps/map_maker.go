package game_maps

import (
	"encoding/json"
	"fmt"
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/geo"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/google/uuid"
)

type MapType string

const (
	MapDefault MapType = "meta/default.json"
)

func CreateMap(mapType MapType) (*BaseMap, error) {
	// Get the directory of this source file
	_, filename, _, ok := runtime.Caller(0)
	if !ok {
		return nil, fmt.Errorf("failed to get current file path")
	}
	// Get the directory containing this file
	dir := filepath.Dir(filename)
	// Construct path relative to this file
	mapPath := filepath.Join(dir, string(mapType))
	return CreateMapFromFile(mapPath)
}

// The characters of a layout that are not open space. Any other character is.
const (
	cellBlock   = 'B'
	cellJumpPad = 'J'
	cellSpikes  = 'S'
	cellCrumble = 'C'
)

// layoutRows returns the rows of layout text, each trimmed. Blank lines are skipped, and rows may
// differ in length.
func layoutRows(layout string) []string {
	lines := strings.Split(strings.TrimSpace(layout), "\n")
	rows := make([]string, 0, len(lines))
	for _, line := range lines {
		if line = strings.TrimSpace(line); len(line) > 0 {
			rows = append(rows, line)
		}
	}
	return rows
}

// parseLayout turns layout text into a grid of cells, true where the cell is
// a block ('B'). Blank lines are skipped, and rows may differ in length.
func parseLayout(layout string) [][]bool {
	rows := layoutRows(layout)
	grid := make([][]bool, 0, len(rows))
	for _, row := range rows {
		gridRow := make([]bool, len(row))
		for x := range len(row) {
			gridRow[x] = row[x] == cellBlock
		}
		grid = append(grid, gridRow)
	}
	return grid
}

// cellsOf returns the cells of layout text that have the character char, as [column, row], in
// row-major order.
func cellsOf(layout string, char byte) [][2]int {
	var cells [][2]int
	for y, row := range layoutRows(layout) {
		for x := range len(row) {
			if row[x] == char {
				cells = append(cells, [2]int{x, y})
			}
		}
	}
	return cells
}

// runsOf returns the unbroken runs of cells of layout text that have the character char, each
// within one row, as mergedRects of height 1, in row-major order.
func runsOf(layout string, char byte) []mergedRect {
	var runs []mergedRect
	for y, row := range layoutRows(layout) {
		for x := 0; x < len(row); x++ {
			if row[x] != char {
				continue
			}
			start := x
			for x < len(row) && row[x] == char {
				x++
			}
			runs = append(runs, mergedRect{X: start, Y: y, Width: x - start, Height: 1})
		}
	}
	return runs
}

// crumbleRuns returns the crumbling platforms of layout text, one per unbroken run of 'C' in a row,
// in row-major order, or an error if one is shorter than constants.CrumbleMinCells.
func crumbleRuns(layout string) ([]mergedRect, error) {
	runs := runsOf(layout, cellCrumble)
	for _, run := range runs {
		if run.Width < constants.CrumbleMinCells {
			return nil, fmt.Errorf("the crumbling platform at column %d of row %d has %d cells, want at least %d",
				run.X, run.Y, run.Width, constants.CrumbleMinCells)
		}
	}
	return runs, nil
}

// mergedRect is an axis-aligned rectangle of block cells, in cell coordinates.
// X and Y are the column and row of its top-left cell.
type mergedRect struct {
	X      int
	Y      int
	Width  int
	Height int
}

// mergeCells partitions the block cells of grid into merged rectangles with a
// greedy row-major scan. At the first block cell not yet covered, the scan
// extends right while cells are blocks and uncovered, then extends that run
// down while every cell of the next row's span is a block and uncovered.
// Rectangles are returned in scan order. A position past the end of a row is
// empty.
func mergeCells(grid [][]bool) []mergedRect {
	covered := make([][]bool, len(grid))
	for y := range grid {
		covered[y] = make([]bool, len(grid[y]))
	}
	open := func(x, y int) bool {
		return y < len(grid) && x < len(grid[y]) && grid[y][x] && !covered[y][x]
	}
	spanOpen := func(x, y, width int) bool {
		for dx := 0; dx < width; dx++ {
			if !open(x+dx, y) {
				return false
			}
		}
		return true
	}

	rects := make([]mergedRect, 0)
	for y := range grid {
		for x := range grid[y] {
			if !open(x, y) {
				continue
			}
			width := 1
			for open(x+width, y) {
				width++
			}
			height := 1
			for spanOpen(x, y+height, width) {
				height++
			}
			for cy := y; cy < y+height; cy++ {
				for cx := x; cx < x+width; cx++ {
					covered[cy][cx] = true
				}
			}
			rects = append(rects, mergedRect{X: x, Y: y, Width: width, Height: height})
		}
	}
	return rects
}

// rectCorners returns the pixel corner points of a merged rectangle:
// top-left, top-right, bottom-right, bottom-left.
func rectCorners(r mergedRect) []*geo.Point {
	blockSize := constants.BlockSizeUnitPixels
	left := float64(r.X) * blockSize
	top := float64(r.Y) * blockSize
	right := float64(r.X+r.Width) * blockSize
	bottom := float64(r.Y+r.Height) * blockSize
	return []*geo.Point{
		{X: left, Y: top},
		{X: right, Y: top},
		{X: right, Y: bottom},
		{X: left, Y: bottom},
	}
}

// solidCorners returns the corner points of the solid shape of a merged rectangle in a canvas of
// canvasX by canvasY px, in the order of rectCorners, and whether they differ from the rectangle's
// own. On each edge of the canvas that the rectangle touches, its solid shape reaches on to the wrap
// line, constants.RoomWrapDistancePx past the edge. A player or an arrow can be up to there, out of
// sight, before it wraps, so a wall that ended at the edge could be got around: a player could get
// under a floor at the bottom or onto a roof at the top, and from there beside a wall at a side
// edge, where it would fall and wrap for ever.
func solidCorners(r mergedRect, canvasX, canvasY float64) ([]*geo.Point, bool) {
	corners := rectCorners(r)
	left, top, right, bottom := corners[0].X, corners[0].Y, corners[2].X, corners[2].Y
	reach := constants.RoomWrapDistancePx
	reaches := false
	if left <= 0 && left > -reach {
		left, reaches = -reach, true
	}
	if top <= 0 && top > -reach {
		top, reaches = -reach, true
	}
	if right >= canvasX && right < canvasX+reach {
		right, reaches = canvasX+reach, true
	}
	if bottom >= canvasY && bottom < canvasY+reach {
		bottom, reaches = canvasY+reach, true
	}
	return []*geo.Point{
		{X: left, Y: top},
		{X: right, Y: top},
		{X: right, Y: bottom},
		{X: left, Y: bottom},
	}, reaches
}

// CreateMapFromFile loads a map from a JSON metadata file and returns a BaseMap
func CreateMapFromFile(filePath string) (*BaseMap, error) {
	data, err := os.ReadFile(filePath) //nolint:gosec // G304: path comes from CreateMap, whose MapType callers check with IsValidMapType
	if err != nil {
		return nil, fmt.Errorf("failed to read map file: %v", err)
	}

	var metadata MapMetadata
	if err := json.Unmarshal(data, &metadata); err != nil {
		return nil, fmt.Errorf("failed to parse map metadata: %v", err)
	}

	// Convert layout to game objects
	objects := make([]game_objects.GameObject, 0)

	// Read layout file
	layoutData, err := os.ReadFile(filepath.Join(filepath.Dir(filePath), metadata.LayoutFile))
	if err != nil {
		return nil, fmt.Errorf("failed to read layout file: %v", err)
	}

	grid := parseLayout(string(layoutData))
	crumbles, err := crumbleRuns(string(layoutData))
	if err != nil {
		return nil, fmt.Errorf("invalid layout file %s: %w", metadata.LayoutFile, err)
	}

	// Create one block per merged rectangle of 'B' cells, in scan order. One on an edge of the
	// canvas is solid past it, up to the wrap line.
	canvasX := float64(metadata.ViewSize.X) * constants.BlockSizeUnitPixels
	canvasY := float64(metadata.ViewSize.Y) * constants.BlockSizeUnitPixels
	for _, rect := range mergeCells(grid) {
		id := uuid.New().String()
		if solid, reaches := solidCorners(rect, canvasX, canvasY); reaches {
			objects = append(objects, game_objects.NewEdgeBlockGameObject(id, rectCorners(rect), solid))
		} else {
			objects = append(objects, game_objects.NewBlockGameObject(id, rectCorners(rect)))
		}
	}

	// Then one jump pad per 'J' cell and spikes per 'S' cell, each in row-major order
	blockSize := constants.BlockSizeUnitPixels
	for _, cell := range cellsOf(string(layoutData), cellJumpPad) {
		objects = append(objects, game_objects.NewJumpPadGameObject(uuid.New().String(),
			float64(cell[0])*blockSize, float64(cell[1])*blockSize, blockSize, blockSize))
	}
	for _, cell := range cellsOf(string(layoutData), cellSpikes) {
		objects = append(objects, game_objects.NewSpikesGameObject(uuid.New().String(),
			float64(cell[0])*blockSize, float64(cell[1])*blockSize, blockSize, blockSize))
	}
	// And last one crumbling platform per run of 'C' cells in a row, in row-major order
	for _, run := range crumbles {
		objects = append(objects, game_objects.NewCrumbleGameObject(uuid.New().String(), rectCorners(run)))
	}

	// Convert spawn locations to pixel coordinates
	spawnLocations := make([]*Coords, len(metadata.SpawnLocations))
	for i, spawn := range metadata.SpawnLocations {
		spawnLocations[i] = &Coords{
			X: float64(spawn.X-metadata.Origin.X) * float64(constants.BlockSizeUnitPixels),
			Y: float64(spawn.Y-metadata.Origin.Y) * float64(constants.BlockSizeUnitPixels),
		}
	}

	// Convert origin to pixel coordinates
	originCoords := &Coords{
		X: float64(metadata.Origin.X) * float64(constants.BlockSizeUnitPixels),
		Y: float64(metadata.Origin.Y) * float64(constants.BlockSizeUnitPixels),
	}

	return NewBaseMap(
		metadata.MapName,
		metadata.Theme,
		objects,
		spawnLocations,
		int32(float64(metadata.ViewSize.X)*float64(constants.BlockSizeUnitPixels)),
		int32(float64(metadata.ViewSize.Y)*float64(constants.BlockSizeUnitPixels)),
		originCoords,
	), nil
}
