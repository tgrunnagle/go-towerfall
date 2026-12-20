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

// errNoSettings is the error for a training room, which has no settings
const errNoSettings roomConflict = "A training room has no settings"

// validateSettings checks settings that a request to change the room's settings asks for, as a
// request to create a game would check them, and the map they choose. A room created with a seed
// cannot have item drops. It reads only what is set during construction, so it needs no lock.
func (r *GameRoom) validateSettings(settings *types.RoomSettings) error {
	req := settingsRequest(settings)
	if r.seeded {
		req.Seed = new(int64)
	}
	if err := cmp.Or(validateRounds(req), validateItemDrops(req), validateDisabledFeatures(req)); err != nil {
		return err
	}
	if settings.MapType != "" && r.mapOfType(settings.MapType) == nil {
		return fmt.Errorf("unknown mapType %q", settings.MapType)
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
// that ask for the same are equal. It keeps roomName and mapType as they are.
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
	normalized.MapType = settings.MapType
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
// player with the ID given, and reports whether anything changed: the name, the settings in effect
// or those that wait. Only the game master may change them. In free play, and in a match room in
// waiting or paused, they are in effect at once, and any change that waited is dropped. In any other
// phase of a match room they wait for the next round (see applyPendingSettings), where a second
// change replaces the one that waits, and one that equals the settings in effect drops it. A
// roomName renames the room in every phase, at once, and an empty one keeps its name. The check of
// the game master and of the phase and the change are one hold of simLock, so neither the role nor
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
	// is the settings without the name, so that the comparisons and applySettings see only the
	// other settings
	name := cmp.Or(settings.RoomName, r.name)
	renamed := name != r.name
	r.name = name
	rest := *settings
	rest.RoomName = ""
	if !r.changesAtOnce() {
		// The map that waits goes with the settings that wait
		return r.setPendingSettings(&rest) || renamed, nil
	}
	mapType := rest.MapType
	rest.MapType = ""
	changed := r.pendingSettings != nil
	r.pendingSettings = nil
	// The map comes first: a switch to a match then starts its round 1 countdown on it, with the
	// players held, and a switch to free play stays on it
	if mapType != "" {
		r.chooseMap(r.mapOfType(mapType))
		changed = true
	}
	if !reflect.DeepEqual(&rest, r.settings) {
		r.applySettings(&rest)
		changed = true
	}
	return changed || renamed, nil
}

// changesAtOnce reports whether a change of settings is in effect at once: in free play, and in a
// match room in waiting or paused, where no round is on or about to start. The caller must hold
// simLock.
func (r *GameRoom) changesAtOnce() bool {
	m := r.match
	return m == nil || m.phase == types.MatchPhaseWaiting || m.phase == types.MatchPhasePaused
}

// setPendingSettings makes settings, with the map they choose if any, those that wait for the next
// round, in place of any that wait, or drops those that wait when settings equal the settings in
// effect and choose no map, and reports whether that changed what waits. The caller must hold
// simLock.
func (r *GameRoom) setPendingSettings(settings *types.RoomSettings) bool {
	if reflect.DeepEqual(settings, r.settings) {
		changed := r.pendingSettings != nil
		r.pendingSettings = nil
		return changed
	}
	if reflect.DeepEqual(settings, r.pendingSettings) {
		return false
	}
	r.pendingSettings = settings
	return true
}

// applyPendingSettings puts the settings that wait for the next round in effect, if any wait. The
// next round is the end of the wait of round_over or match_over: it runs before startRound() and
// before endMatchOver() starts a new match or enters waiting, and so before startMatch() fills the
// teams and clears the wins. A pause keeps them, and its end applies them, as the end of
// match_over. A map that waits becomes the next round's, in place of one that rotation would draw;
// if the settings end the match (a switch to free play), the room is put on it at once. The next
// update is a full one, so that every player sees that nothing waits any more. It reports whether
// the settings changed the teams of the match, after which the next round is round 1 of a new
// match. The caller must hold simLock.
func (r *GameRoom) applyPendingSettings() bool {
	pending := r.pendingSettings
	if pending == nil {
		return false
	}
	r.pendingSettings = nil
	r.fullUpdateOwed = true
	settings := *pending
	settings.MapType = ""
	teamsChanged := false
	if !reflect.DeepEqual(&settings, r.settings) {
		teamsChanged = r.applySettings(&settings)
	}
	if pending.MapType == "" {
		return teamsChanged
	}
	// After the settings, as a switch to free play ends the match and its next round
	if next := r.mapOfType(pending.MapType); r.match == nil {
		r.chooseMap(next)
	} else {
		r.nextRoundMap = next
	}
	return teamsChanged
}

// applySettings puts settings in place of the room's, in effect at once: every check of an
// optional feature reads them, and the match takes its count of wins and sudden death from them.
// A new count keeps the wins, so the next round win whose winner then has at least that many wins
// the match. Turning items on starts the wait for the first item now, with the new kinds. While
// items stay on, new kinds or a new interval leave the running wait as it is. Turning them off
// leaves an item that lies in the room until it is taken. roundsToWin above 0 in free play starts
// a match, and 0 in a match room ends it (see startMatchMode and endMatchMode). A change of teams
// in a match room changes the players' teams at once (see changeTeams), and it reports that, as
// the match that follows must be a new one: the caller's phase starts it. The caller must hold
// simLock.
func (r *GameRoom) applySettings(settings *types.RoomSettings) bool {
	teamsChanged := settings.Teams != r.settings.Teams
	r.applyItemDrops(settings)
	r.settings = settings
	switch m := r.match; {
	case m == nil && settings.RoundsToWin > 0:
		r.startMatchMode(settings)
	case m != nil && settings.RoundsToWin == 0:
		r.endMatchMode()
	case m != nil:
		m.roundsToWin = settings.RoundsToWin
		m.suddenDeath = settings.SuddenDeath
		if teamsChanged {
			r.changeTeams(settings.Teams)
			return true
		}
	}
	return false
}

// changeTeams turns the teams of a match room on or off: on splits the players at random into two
// teams (see splitTeams), and off takes every player off its team. The wins of players and those of
// teams do not convert, so they start at 0, and a pause drops the winner and the awards of the match
// that ended, which the scores no longer show. A room in waiting starts its match once two players
// are in it, a pause starts a new match at its end, and the end of round_over must start one (see
// advanceMatch). The caller must hold simLock.
func (r *GameRoom) changeTeams(on bool) {
	m := r.match
	m.teams = on
	r.teams = on
	m.clearWins()
	if m.phase == types.MatchPhasePaused {
		m.winnerID, m.winnerName = "", ""
		m.winnerTeam = game_objects.NoTeam
		m.awards = nil
	}
	if on {
		r.splitTeams()
	} else {
		r.clearTeams()
	}
}

// startMatchMode switches a room in free play to matches by settings: the scores and the stats
// start at 0, and with two players the countdown of round 1 starts at once, else the room waits for
// a second player. With teams the players are split at random into two teams first (see
// splitTeams). The caller must hold simLock, and not LockObject.
func (r *GameRoom) startMatchMode(settings *types.RoomSettings) {
	now := r.clock.Now()
	r.match = newMatch(settings.RoundsToWin, settings.SuddenDeath, settings.Teams)
	r.teams = settings.Teams
	if settings.Teams {
		r.splitTeams()
	}
	r.match.enter(types.MatchPhaseWaiting, now)
	r.matchRoom.Store(true)
	r.nextRoundMap = nil
	r.LockObject.Lock()
	r.clearPlayerStats()
	r.LockObject.Unlock()
	if len(r.playerObjects()) >= matchMinPlayers {
		r.startMatch(now)
	}
}

// endMatchMode switches a match room to free play: the match ends with its scores and its teams,
// and every player is placed, alive, at a spawn location, and respawns from then on as in free
// play. It comes in waiting or paused, or at the next round, never during a round. The next update
// is a full one, without match. The caller must hold simLock.
func (r *GameRoom) endMatchMode() {
	r.match = nil
	r.matchRoom.Store(false)
	r.teams = false
	r.nextRoundMap = nil
	r.clearTeams()
	r.restartPlayers()
	r.fullUpdateOwed = true
}

// applyItemDrops puts the item drops of settings in place. The caller must hold simLock, and must
// make settings the room's next.
func (r *GameRoom) applyItemDrops(settings *types.RoomSettings) {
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
}
