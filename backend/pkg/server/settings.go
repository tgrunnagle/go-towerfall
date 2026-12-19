package server

import (
	"cmp"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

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
// off. An empty list is the same as none. A training room takes none, except a stepped room, which
// takes those that are not match only.
func validateDisabledFeatures(req *CreateGameHTTPRequest) error {
	if len(req.DisabledFeatures) == 0 {
		return nil
	}
	if req.TrainingMode && !req.Stepped {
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

// errNotGameMaster is the error of a request of the game master from a player that is not the
// game master, as the role may have passed since the request was let in.
var errNotGameMaster = errors.New("not the game master")

// roomConflict is the error of a change of settings, a pause or a resume that the state of the
// room refuses, not a fault of the request. Its text is the error the client gets.
type roomConflict string

func (c roomConflict) Error() string { return string(c) }

const (
	// errNoSettings is the error for a training room, which has no settings
	errNoSettings roomConflict = "A training room has no settings"
	// errSettingsDuringRound is the error for a change while a round is played
	errSettingsDuringRound roomConflict = "Settings change between rounds"
	// errRoundsToWinDuringMatch is the error for a change of roundsToWin while a match is on, as
	// it applies to a new match
	errRoundsToWinDuringMatch roomConflict = "roundsToWin changes between matches"
)

// roundsToWinPhases are the phases in which a change of roundsToWin applies to the next match:
// outside a match.
var roundsToWinPhases = []types.MatchPhase{types.MatchPhaseWaiting, types.MatchPhaseMatchOver, types.MatchPhasePaused}

// validateSettings checks settings that a request to change the room's settings asks for, as a
// request to create a game would check them. A match room stays one and a room in free play
// stays in free play, a room with teams keeps them, and a room created with a seed cannot have
// item drops. It reads only what is set during construction, so it needs no lock.
func (r *GameRoom) validateSettings(settings *types.RoomSettings) error {
	req := settingsRequest(settings)
	if r.seeded {
		req.Seed = new(int64)
	}
	if err := cmp.Or(validateRounds(req), validateItemDrops(req), validateDisabledFeatures(req)); err != nil {
		return err
	}
	switch {
	case r.match != nil && settings.RoundsToWin == 0:
		return errors.New("roundsToWin must be above 0 in a match room")
	case r.match == nil && settings.RoundsToWin != 0:
		return errors.New("roundsToWin must be 0 in free play")
	case r.match != nil && settings.Teams != r.match.teams:
		return errors.New("teams cannot be changed")
	}
	return nil
}

// settingsRequest returns the request to create a game that asks for settings.
func settingsRequest(settings *types.RoomSettings) *CreateGameHTTPRequest {
	req := &CreateGameHTTPRequest{
		RoundsToWin:      settings.RoundsToWin,
		MapRotation:      settings.MapRotation,
		SuddenDeath:      settings.SuddenDeath,
		Teams:            settings.Teams,
		ItemDrops:        settings.ItemDrops,
		ItemKinds:        settings.ItemKinds,
		DisabledFeatures: settings.DisabledFeatures,
	}
	if settings.ItemDropIntervalSec != nil {
		req.ItemDropIntervalSec = *settings.ItemDropIntervalSec
	}
	return req
}

// normalizeSettings returns valid settings written as a full update writes them, so that two
// that ask for the same are equal. It keeps roomName as it is.
func normalizeSettings(settings *types.RoomSettings) *types.RoomSettings {
	req := settingsRequest(settings)
	normalized := newRoomSettings(&roomConfig{
		roundsToWin:      req.RoundsToWin,
		mapRotation:      req.MapRotation,
		suddenDeath:      req.SuddenDeath,
		teams:            req.Teams,
		itemDrops:        req.ItemDrops,
		itemKinds:        req.ItemKinds,
		itemDropInterval: time.Duration(req.ItemDropIntervalSec) * time.Second,
		disabledFeatures: req.DisabledFeatures,
	})
	normalized.RoomName = settings.RoomName
	return normalized
}

// MaxRoomNameLength is the most characters a room name may have, as many as a player name.
const MaxRoomNameLength = MaxPlayerNameLength

// validateRoomName checks a room name that a request to create a game or to change the settings
// asks for: it is required, not only spaces, and has at most MaxRoomNameLength characters.
func validateRoomName(name string) error {
	if strings.TrimSpace(name) == "" {
		return errors.New("RoomName is required")
	}
	if utf8.RuneCountInString(name) > MaxRoomNameLength {
		return fmt.Errorf("RoomName must have at most %d characters", MaxRoomNameLength)
	}
	return nil
}

// RoomName returns the room's name, which the game master may change while the room runs.
func (r *GameRoom) RoomName() string {
	r.simLock.Lock()
	defer r.simLock.Unlock()
	return r.name
}

// changeSettings makes settings, which must be valid and normalized, the room's settings for the
// player with the ID given, and reports whether they changed. Only the game master may change
// them, and in a match room only between rounds; roundsToWin only outside a match, so that it
// applies to a new match. Settings that equal the room's change nothing, also while a round is
// played. A roomName renames the room, and an empty one keeps its name; settings that differ from
// the room's only in the name are a rename, which is accepted in every phase. The check of the
// game master and of the phase and the change are one hold of simLock, so neither the role nor
// the phase can change in between.
func (r *GameRoom) changeSettings(playerID string, settings *types.RoomSettings) (bool, error) {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	if r.GameMasterID() != playerID {
		return false, errNotGameMaster
	}
	if r.settings == nil {
		return false, errNoSettings
	}
	// The room keeps its name apart from its settings, since a training room has a name too. rest
	// is the settings without the name, so that the comparison with the room's settings and
	// applySettings see only the other settings, and a change of the name alone is a rename
	name := cmp.Or(settings.RoomName, r.name)
	rest := *settings
	rest.RoomName = ""
	if reflect.DeepEqual(&rest, r.settings) {
		changed := name != r.name
		r.name = name
		return changed, nil
	}
	if m := r.match; m != nil {
		if m.phase == types.MatchPhaseCountdown || m.phase == types.MatchPhasePlaying {
			return false, errSettingsDuringRound
		}
		if rest.RoundsToWin != m.roundsToWin && !slices.Contains(roundsToWinPhases, m.phase) {
			return false, errRoundsToWinDuringMatch
		}
	}
	r.applySettings(&rest)
	r.name = name
	return true, nil
}

// applySettings puts settings in place of the room's, in effect at once: every check of an
// optional feature reads them, and the match takes its count of wins and sudden death from them.
// Turning items on starts the wait for the first item now, with the new kinds. While items stay
// on, new kinds or a new interval leave the running wait as it is. Turning them off leaves an
// item that lies in the room until it is taken. The caller must hold simLock.
func (r *GameRoom) applySettings(settings *types.RoomSettings) {
	if m := r.match; m != nil {
		m.roundsToWin = settings.RoundsToWin
		m.suddenDeath = settings.SuddenDeath
	}
	if settings.ItemDrops {
		interval := time.Duration(*settings.ItemDropIntervalSec) * time.Second
		kinds := slices.Clone(settings.ItemKinds)
		if r.itemDropsOn() {
			r.itemDrops.setKinds(kinds, interval)
		} else {
			previous := r.itemDrops
			r.itemDrops = newItemDrops(kinds, interval, r.clock.Now())
			if previous != nil {
				r.itemDrops.last, r.itemDrops.item = previous.last, previous.item
			}
		}
	}
	r.settings = settings
}
