package game_maps

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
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

func TestMergeCells_TableDriven(t *testing.T) {
	t.Parallel()

	tests := []struct {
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
			layout: layout("BBB", "B", "BB"),
			wantRects: []mergedRect{
				{X: 0, Y: 0, Width: 3, Height: 1},
				{X: 0, Y: 1, Width: 1, Height: 2},
				{X: 1, Y: 2, Width: 1, Height: 1},
			},
		},
	}

	for _, tt := range tests {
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

	layouts := map[string]string{
		"2x2 square":             layout("BB", "BB"),
		"row of 5":               layout("BBBBB"),
		"L of 3":                 layout("B.", "BB"),
		"diagonal pair":          layout("B.", ".B"),
		"3x3 ring":               layout("BBB", "B.B", "BBB"),
		"empty layout":           layout("...", "..."),
		"rows of unequal length": layout("BBB", "B", "BB", "....B", "BB.BB"),
		"spaces are empty":       layout("B B", "BBB"),
	}
	shipped, err := filepath.Glob(filepath.Join("meta", "*_layout.txt"))
	if err != nil {
		t.Fatalf("glob shipped layouts: %v", err)
	}
	if len(shipped) == 0 {
		t.Fatal("found no shipped layouts under meta/")
	}
	for _, path := range shipped {
		data, err := os.ReadFile(path)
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
