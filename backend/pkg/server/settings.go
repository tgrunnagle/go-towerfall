package server

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// The names of the optional features: the features that a room's settings can turn off. They
// are published in requests and updates, so a name is never removed or reused.
const (
	// FeatureComebackShields off: no player starts a round with a comeback shield
	FeatureComebackShields = "comeback_shields"
	// FeatureItemVote off: the next item's kind is drawn as in free play, and there is no vote
	FeatureItemVote = "item_vote"
	// FeatureAwards off: the match carries no awards at match_over
	FeatureAwards = "awards"
	// FeatureJumpPads off: a pad throws nobody up and raises no jump_pad_used
	FeatureJumpPads = "jump_pads"
	// FeatureSpikes off: spikes kill nobody
	FeatureSpikes = "spikes"
	// FeatureCrumblingPlatforms off: no platform is set off, so each stays solid
	FeatureCrumblingPlatforms = "crumbling_platforms"
)

// optionalFeature is an optional feature, with whether only a match room has it.
type optionalFeature struct {
	name      string
	matchOnly bool
}

// optionalFeatures are the optional features.
var optionalFeatures = []optionalFeature{
	{FeatureComebackShields, true},
	{FeatureItemVote, true},
	{FeatureAwards, true},
	{FeatureJumpPads, false},
	{FeatureSpikes, false},
	{FeatureCrumblingPlatforms, false},
}

// validateDisabledFeatures checks the optional features that a request to create a game turns
// off. An empty list is the same as none.
func validateDisabledFeatures(req *CreateGameHTTPRequest) error {
	if len(req.DisabledFeatures) == 0 {
		return nil
	}
	if req.TrainingMode {
		return errors.New("disabledFeatures cannot be combined with trainingMode")
	}
	for i, name := range req.DisabledFeatures {
		feature := slices.IndexFunc(optionalFeatures, func(f optionalFeature) bool { return f.name == name })
		if feature < 0 {
			return fmt.Errorf("disabledFeatures has an unknown feature %q", name)
		}
		if slices.Contains(req.DisabledFeatures[:i], name) {
			return fmt.Errorf("disabledFeatures has the feature %q more than once", name)
		}
		if optionalFeatures[feature].matchOnly && req.RoundsToWin == 0 {
			return fmt.Errorf("disabledFeatures has %q, which requires roundsToWin", name)
		}
	}
	return nil
}

// newRoomSettings returns the settings of a room built with config, written as a request to
// create it would write them.
func newRoomSettings(config *roomConfig) *types.RoomSettings {
	settings := &types.RoomSettings{
		RoundsToWin: config.roundsToWin,
		MapRotation: config.mapRotation,
		SuddenDeath: config.suddenDeath,
		Teams:       config.teams,
		ItemDrops:   config.itemDrops,
	}
	if config.itemDrops {
		if !isEveryItemKind(config.itemKinds) {
			settings.ItemKinds = slices.Clone(config.itemKinds)
		}
		intervalSec := int(config.itemDropInterval / time.Second)
		settings.ItemDropIntervalSec = &intervalSec
	}
	if len(config.disabledFeatures) > 0 {
		settings.DisabledFeatures = slices.Sorted(slices.Values(config.disabledFeatures))
	}
	return settings
}

// isEveryItemKind reports whether kinds are all the kinds of items, or none, which means all.
func isEveryItemKind(kinds []string) bool {
	if len(kinds) == 0 {
		return true
	}
	for _, kind := range game_objects.ItemKinds() {
		if !slices.Contains(kinds, kind.Kind) {
			return false
		}
	}
	return true
}

// cloneSettings returns a copy of settings, or nil for nil, that shares nothing with them, so
// that an update keeps the settings it was read with.
func cloneSettings(settings *types.RoomSettings) *types.RoomSettings {
	if settings == nil {
		return nil
	}
	clone := *settings
	clone.ItemKinds = slices.Clone(settings.ItemKinds)
	clone.DisabledFeatures = slices.Clone(settings.DisabledFeatures)
	if settings.ItemDropIntervalSec != nil {
		intervalSec := *settings.ItemDropIntervalSec
		clone.ItemDropIntervalSec = &intervalSec
	}
	return &clone
}

// featureOff reports whether the room's settings turn an optional feature off. A training room
// has every feature on. The caller must hold simLock.
func (r *GameRoom) featureOff(name string) bool {
	return r.settings != nil && slices.Contains(r.settings.DisabledFeatures, name)
}
