package game_objects

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// TestGameObjects_NoDirectWallClockUse keeps simulation code on the room's sim
// clock: no file in this package may read the wall clock directly, and non-test
// files may not wait on or schedule by real time either.
func TestGameObjects_NoDirectWallClockUse(t *testing.T) {
	t.Parallel()

	// Forbidden in every file, tests included: these read the wall clock.
	forbiddenEverywhere := map[string]bool{"Now": true, "Since": true, "Until": true, "AfterFunc": true}
	// Also forbidden in non-test files: these wait on or schedule by real time.
	// Tests may still sleep, to show that real time alone changes nothing.
	forbiddenInCode := map[string]bool{"Sleep": true, "After": true, "Tick": true, "NewTimer": true, "NewTicker": true}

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

		isTest := strings.HasSuffix(file, "_test.go")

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
		if timeName == "." {
			// A dot-import makes Now() and Since() bare identifiers this scan cannot attribute.
			t.Errorf("%s: dot-imports time; import it by name so the wall-clock scan can see its uses", file)
			continue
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
			if !ok || pkg.Name != timeName {
				return true
			}
			name := selector.Sel.Name
			if forbiddenEverywhere[name] || (!isTest && forbiddenInCode[name]) {
				t.Errorf("%s: references time.%s; use the room's sim clock instead", fset.Position(selector.Pos()), name)
			}
			return true
		})
	}
}
