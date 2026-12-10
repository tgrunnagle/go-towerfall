package game_objects

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"testing"
)

// TestGameObjects_NoDirectWallClockUse keeps simulation code on the room's sim
// clock: no file in this package may call the wall clock directly.
func TestGameObjects_NoDirectWallClockUse(t *testing.T) {
	t.Parallel()

	forbidden := map[string]bool{"Now": true, "Since": true, "AfterFunc": true}

	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("failed to list package files: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("found no Go files to scan")
	}

	fset := token.NewFileSet()
	for _, file := range files {
		parsed, err := parser.ParseFile(fset, file, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatalf("failed to parse %s: %v", file, err)
		}

		// Find the name the file imports the time package under, if any.
		timeName := ""
		for _, imp := range parsed.Imports {
			path, err := strconv.Unquote(imp.Path.Value)
			if err != nil || path != "time" {
				continue
			}
			timeName = "time"
			if imp.Name != nil {
				timeName = imp.Name.Name
			}
		}
		if timeName == "" || timeName == "_" {
			continue
		}

		ast.Inspect(parsed, func(node ast.Node) bool {
			selector, ok := node.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			pkg, ok := selector.X.(*ast.Ident)
			if ok && pkg.Name == timeName && forbidden[selector.Sel.Name] {
				t.Errorf("%s: references time.%s; read the room's sim clock instead", fset.Position(selector.Pos()), selector.Sel.Name)
			}
			return true
		})
	}
}
