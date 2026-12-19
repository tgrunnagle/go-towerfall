package game_objects

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"
)

// botConstantsPath is bot2's constants module, from this package's directory.
var botConstantsPath = filepath.Join("..", "..", "..", "..", "bot2", "src", "bot", "models", "constants.py")

// pythonKinds returns the strings of the tuple assigned to name at the start of a line of
// source, in their order.
func pythonKinds(t *testing.T, source, name string) []string {
	t.Helper()
	tuple := regexp.MustCompile(`(?ms)^` + name + `: tuple\[str, \.\.\.\] = \((.*?)\)`).FindStringSubmatch(source)
	if tuple == nil {
		t.Fatalf("found no %s in %s", name, botConstantsPath)
	}
	var kinds []string
	for _, match := range regexp.MustCompile(`"(\w+)"`).FindAllStringSubmatch(tuple[1], -1) {
		kinds = append(kinds, match[1])
	}
	return kinds
}

// The bots' observation one-hot encodes the item kinds in the order ItemKinds lists them, so a kind
// added here must be added to bot2 too. bot2's TestItemKinds.test_match_backend makes the same
// comparison from the other side, since CI runs only the components whose files a PR changes.
func TestItemKinds_MatchBotObservation(t *testing.T) {
	t.Parallel()
	data, err := os.ReadFile(botConstantsPath)
	if err != nil {
		t.Fatalf("read bot2 constants: %v", err)
	}
	source := string(data)

	var all, arrows []string
	for _, kind := range ItemKinds() {
		all = append(all, kind.Kind)
		if kind.Type == ItemTypeArrow {
			arrows = append(arrows, kind.Kind)
		}
	}
	if got := pythonKinds(t, source, "ITEM_KINDS"); !slices.Equal(got, all) {
		t.Errorf("bot2 ITEM_KINDS = %v, want ItemKinds() %v", got, all)
	}
	if got := pythonKinds(t, source, "ARROW_ITEM_KINDS"); !slices.Equal(got, arrows) {
		t.Errorf("bot2 ARROW_ITEM_KINDS = %v, want the arrow items of ItemKinds() %v", got, arrows)
	}
}
