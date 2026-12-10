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

// parseLayout turns layout text into a grid of cells, true where the cell is
// a block ('B'). Blank lines are skipped, and rows may differ in length.
func parseLayout(layout string) [][]bool {
	rows := strings.Split(strings.TrimSpace(layout), "\n")
	grid := make([][]bool, 0, len(rows))
	for _, row := range rows {
		row = strings.TrimSpace(row)
		if len(row) == 0 {
			continue
		}
		gridRow := make([]bool, len(row))
		for x, char := range row {
			gridRow[x] = char == 'B'
		}
		grid = append(grid, gridRow)
	}
	return grid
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

// gets the corner points for a block at layout index (x, y)
func findBlockCorners(xIndex int, yIndex int) []*geo.Point {
	// Convert grid coordinates to pixel coordinates
	blockSize := constants.BlockSizeUnitPixels
	x := float64(xIndex) * blockSize
	y := float64(yIndex) * blockSize

	// Create a rectangle for this single block
	return []*geo.Point{
		{X: x, Y: y},                         // Top-left
		{X: x + blockSize, Y: y},             // Top-right
		{X: x + blockSize, Y: y + blockSize}, // Bottom-right
		{X: x, Y: y + blockSize},             // Bottom-left
	}
}

// CreateMapFromFile loads a map from a JSON metadata file and returns a BaseMap
func CreateMapFromFile(filePath string) (*BaseMap, error) {
	data, err := os.ReadFile(filePath)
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

	// Create blocks for each 'B' in the layout
	for y := range grid {
		for x := range grid[y] {
			if !grid[y][x] {
				continue
			}

			// Get the corner points for this block
			points := findBlockCorners(x, y)

			// Create a block object
			block := game_objects.NewBlockGameObject(
				uuid.New().String(),
				points,
			)
			objects = append(objects, block)
		}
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
		objects,
		spawnLocations,
		int32(float64(metadata.ViewSize.X)*float64(constants.BlockSizeUnitPixels)),
		int32(float64(metadata.ViewSize.Y)*float64(constants.BlockSizeUnitPixels)),
		originCoords,
	), nil
}
