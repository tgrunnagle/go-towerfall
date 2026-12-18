package game_maps

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// index in the layout
type LayoutIndex struct {
	X int `json:"x"`
	Y int `json:"y"`
}

// size of the map in blocks
type ViewSize struct {
	X int `json:"x"`
	Y int `json:"y"`
}

type MapMetadata struct {
	MapName        string        `json:"map_name"`
	Theme          string        `json:"theme"` // Art the client draws the map with: a key of ROOM_THEMES in frontend/public/RoomThemes.js
	LayoutFile     string        `json:"layout_file"`
	Origin         LayoutIndex   `json:"origin_index"`
	SpawnLocations []LayoutIndex `json:"spawn_indices"`
	ViewSize       ViewSize      `json:"view_size"`
	MapType        MapType       `json:"-"` // Not read from JSON, populated after reading the file
}

// metaDir returns the directory of the maps' files, next to this source file
func metaDir() (string, error) {
	_, filename, _, ok := runtime.Caller(0)
	if !ok {
		return "", fmt.Errorf("failed to get current file path")
	}
	return filepath.Join(filepath.Dir(filename), "meta"), nil
}

// ViewLayout returns the part of the map's layout that the room shows: ViewSize.Y
// rows of ViewSize.X cells from the origin, each 'B' for a block, 'J' for a jump pad,
// 'S' for spikes, 'C' for a cell of a crumbling platform and '.' for open space. A cell
// past the end of the layout is open.
func (md *MapMetadata) ViewLayout() ([]string, error) {
	dir, err := metaDir()
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(filepath.Join(dir, md.LayoutFile)) //nolint:gosec // G304: layout_file comes from a map file in this package's own meta directory
	if err != nil {
		return nil, fmt.Errorf("failed to read layout file %s: %w", md.LayoutFile, err)
	}

	grid := layoutRows(string(data))
	rows := make([]string, md.ViewSize.Y)
	for y := range rows {
		var row strings.Builder
		for x := 0; x < md.ViewSize.X; x++ {
			gridX, gridY := md.Origin.X+x, md.Origin.Y+y
			cell := byte('.')
			if gridY >= 0 && gridY < len(grid) && gridX >= 0 && gridX < len(grid[gridY]) {
				switch char := grid[gridY][gridX]; char {
				case cellBlock, cellJumpPad, cellSpikes, cellCrumble:
					cell = char
				}
			}
			row.WriteByte(cell)
		}
		rows[y] = row.String()
	}
	return rows, nil
}

// GetAllMapsMetadata returns all map metadata found in the meta directory
func GetAllMapsMetadata() ([]*MapMetadata, error) {
	// Convert a filename to a MapType
	toMapType := func(filename string) MapType {
		return MapType("meta/" + filename)
	}
	dir, err := metaDir()
	if err != nil {
		return nil, err
	}

	// List all JSON files in the meta directory
	files, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("failed to read meta directory: %v", err)
	}

	var metadata []*MapMetadata
	for _, file := range files {
		if !file.IsDir() && filepath.Ext(file.Name()) == ".json" {
			// Read and parse the metadata file
			data, err := os.ReadFile(filepath.Join(dir, file.Name())) //nolint:gosec // G304: path is a file listed from this package's own meta directory
			if err != nil {
				return nil, fmt.Errorf("failed to read metadata file %s: %v", file.Name(), err)
			}

			var md MapMetadata
			if err := json.Unmarshal(data, &md); err != nil {
				return nil, fmt.Errorf("failed to parse metadata file %s: %v", file.Name(), err)
			}

			// Set the MapType based on the filename
			md.MapType = toMapType(file.Name())

			// Add the metadata to the list
			metadata = append(metadata, &md)
		}
	}

	return metadata, nil
}

// IsValidMapType checks if a map type is valid (exists in the meta directory)
func IsValidMapType(mapType string) bool {
	metadata, err := GetAllMapsMetadata()
	if err != nil {
		return false
	}

	expectedMapType := MapType("meta/" + mapType + ".json")
	for _, md := range metadata {
		if md.MapType == expectedMapType {
			return true
		}
	}
	return false
}

// GetValidMapTypes returns a list of valid map type names (without path prefix/suffix)
func GetValidMapTypes() ([]string, error) {
	metadata, err := GetAllMapsMetadata()
	if err != nil {
		return nil, err
	}

	mapTypes := make([]string, 0, len(metadata))
	for _, md := range metadata {
		// Extract map type name from "meta/name.json" format
		mapType := string(md.MapType)
		mapType = mapType[5:]              // Remove "meta/" prefix
		mapType = mapType[:len(mapType)-5] // Remove ".json" suffix
		mapTypes = append(mapTypes, mapType)
	}
	return mapTypes, nil
}
