package server

import (
	"errors"
	"fmt"
	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/game_maps"
	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/simclock"
	"go-ws-server/pkg/server/types"
	"go-ws-server/pkg/util"
	"slices"
	"strings"

	"log"
	"maps"
	"math"
	"math/rand"
	"net/netip"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/uuid"
)

// ConnectedPlayer represents a connected player in the game
type ConnectedPlayer struct {
	ID    string
	Name  string
	Token string
	// IsSpectator is whether the person has no player object. Once the player is in a room it is
	// written with both the room's simLock and its LockObject held, and read with either
	IsSpectator bool
	// IsBot marks a bot player: one that joined with isBot. It is the client's own word, so it
	// only takes rights away. A bot player does not keep its room alive, and leaves it with
	// its last connection
	IsBot bool
	// joinedAt is the wall-clock time at which the player was added to its room
	joinedAt time.Time
	// connected is whether the player has an open connection to its room. It is guarded by the
	// room's LockObject
	connected bool
	// lostConnectionAt is the wall-clock time, by the room's clock, at which the player last
	// lost its connection, or joined if it never had one. It is guarded by the room's LockObject
	lostConnectionAt time.Time
}

// PlayerStats holds the statistics of a player since the room's last reset or the start of
// its match
type PlayerStats struct {
	Kills  int `json:"kills"`
	Deaths int `json:"deaths"`
	// SelfKills is how many of the deaths had the player as its own killer. It is not sent,
	// so that the training step API and the stats API keep their keys; it serves the awards
	// of a match
	SelfKills int `json:"-"`
	// ActionCounts is kept by the player's game object. It is zero in the room's own
	// PlayerStats; GetPlayerStats and GetAllPlayerStats fill it in
	game_objects.ActionCounts
}

// Default tick interval constants
const (
	DefaultTickInterval = 20 * time.Millisecond
	MinTickInterval     = 1 * time.Millisecond
	MaxTickInterval     = 1000 * time.Millisecond
	// SpectatorMinUpdateInterval is the minimum interval between spectator updates (~60 FPS)
	SpectatorMinUpdateInterval = 16 * time.Millisecond
)

// TickConfig holds configuration for room tick rate
type TickConfig struct {
	// TickInterval is the duration between game ticks. Default is 20ms.
	// Takes precedence over TickMultiplier if both are set.
	TickInterval time.Duration
	// TickMultiplier is a convenience multiplier for tick speed.
	// 1.0 = normal speed (20ms), 10.0 = 10x faster (2ms), 0.5 = half speed (40ms)
	TickMultiplier float64
}

// TrainingOptions holds configuration for training mode
type TrainingOptions struct {
	// Enabled indicates whether training mode is active
	Enabled bool
	// TickMultiplier for accelerated training (1.0 = normal, 10.0 = 10x speed)
	TickMultiplier float64
	// MaxGameDurationSec is the maximum game duration in seconds (0 = unlimited)
	MaxGameDurationSec int
	// DisableRespawnTimer enables instant respawn when true
	DisableRespawnTimer bool
	// DisableRespawn keeps a dead player dead until the room is reset, as in a round of a
	// match. It overrides DisableRespawnTimer
	DisableRespawn bool
	// MaxKills is the maximum number of kills before game ends (0 = unlimited)
	MaxKills int
}

// SpectatorThrottler manages throttling of game state updates to spectators
// to prevent overwhelming browser clients at high tick rates
type SpectatorThrottler struct {
	mu          sync.Mutex
	lastUpdate  time.Time
	minInterval time.Duration
}

// GameRoom represents an instance of the game being played
type GameRoom struct {
	ID       string `json:"id"`
	Password string `json:"password"`
	RoomCode string `json:"roomCode"`
	// name is the room's name, which the game master may change while the room runs. It is
	// guarded by simLock; RoomName() reads it
	name string

	// simLock is the simulation lock: its holder is the only one that advances or
	// changes the room's simulation. Handling an event with everything it raises and
	// counts, a reset, a join, a leave, and reading the states that go into an update
	// hold it from start to end. It comes before LockObject and any player's
	// eventMutex: a holder of one of those must not wait for it. Nothing writes to a
	// connection while holding it.
	simLock sync.Mutex
	// updateSeq is the number of the room's last update. It is guarded by simLock
	updateSeq int64
	// LockObject guards the room's players, stats, training state and game master
	LockObject sync.Mutex
	// gameMasterID is the ID of the player or spectator who may manage the room's bots, or ""
	// if there is none (see game_master.go). It is guarded by LockObject
	gameMasterID string
	// spectatorsSeq is the number of the room's last list of spectators. It is guarded by LockObject
	spectatorsSeq int64
	// now reads the wall clock, for the connections of the players. It is set once during
	// construction
	now func() time.Time
	// Event manager for this room
	EventManager *GameEventManager
	// Object manager for this room
	ObjectManager *GameObjectManager
	// Last update time
	LastUpdateTime time.Time
	// Map of player ID -> player
	Players map[string]*ConnectedPlayer
	// Map of player ID -> stats (kills/deaths, without the action counts)
	PlayerStats map[string]*PlayerStats
	// wrapPosition wraps a position to the room's canvas, which is the same for every map
	// the room plays on. It is set once during construction
	wrapPosition func(float64, float64) (float64, float64)
	// rotation is every map the room may play on, read when the room is created, so that a round
	// starts and the game master changes the map without reading a file, also once the settings
	// turn map rotation on. rotationTypes are their types, as mapType on POST /api/createGame
	// names them, in the same order. Both are nil in a training room. They are set once during
	// construction
	rotation      []game_maps.Map
	rotationTypes []string
	// nextRoundMap is the map the game master chose for the next round, which the next round's
	// start puts in place of a map that rotation would draw, or nil without one. It is guarded by
	// simLock
	nextRoundMap game_maps.Map

	// Tick configuration
	TickInterval   time.Duration
	TickMultiplier float64

	// Training mode configuration
	TrainingOptions *TrainingOptions
	// Training state tracking
	// roomCreatedTime is set once during construction and never modified
	roomCreatedTime time.Time
	// trainingStartTime is the sim clock reading at the start of the current episode
	// (reset on each Reset() call). It must be accessed with LockObject held.
	trainingStartTime time.Time
	// trainingKillCount is modified during gameplay and must be accessed with LockObject held
	trainingKillCount int
	// trainingEpisode tracks the current episode number (incremented on reset)
	trainingEpisode int

	// SpectatorThrottler for limiting update rate to spectators in training mode
	spectatorThrottler *SpectatorThrottler

	// Tick goroutine management
	tickStopChan chan struct{}
	tickWg       sync.WaitGroup
	tickCallback func(*GameRoom, *game_objects.GameEvent)

	// clock is the room's sim clock. Every game object the room creates reads
	// simulation time from it. It is set once during construction.
	clock game_objects.Clock
	// spawnRand chooses spawn locations, the kinds of items, the maps of a rotation and the teams of
	// a split (see splitTeams). It is seeded during construction and
	// may be reseeded by a seeded reset.
	spawnRand *lockedRand
	// seeded says that the room was created with a seed, which item drops cannot be combined
	// with. It is set once during construction
	seeded bool

	// itemDrops is which items appear and when, and nil in a room that has never had item drops.
	// Once the settings turn items off it stays, so that an item lying in the room is taken as
	// before, but no new one appears (see itemDropsOn)
	itemDrops *itemDrops

	// effects are what the room items that have been taken do to everyone in the room. The
	// pointer is set once during construction
	effects *game_objects.RoomEffects

	// stepClock is the manual clock of a stepped room, and nil for every other
	// room. A stepped room has no tick goroutine; it advances only when stepped.
	stepClock *simclock.ManualClock
	// stepLock serialises the steps of a stepped room.
	stepLock sync.Mutex

	// match is the state of the rounds of a match room, and nil in free play. The game master may
	// switch the room between the two, so the pointer too is guarded by simLock
	match *match
	// matchRoom says whether match is set, for readers that do not hold simLock, such as the SIEM
	// events. Only a holder of simLock sets it, together with match
	matchRoom atomic.Bool
	// teams says that two teams play: the rounds of a match room with teams, or the
	// episodes of a stepped room created with teams. Every player that joins is put on a team. The
	// game master turns it on and off in a match room with match.teams (see changeTeams and
	// startMatchMode), and a switch to free play ends it. It is guarded by simLock
	teams bool

	// settings are the room's settings, and nil in a training room that is not stepped, which has
	// none. Every check of an optional feature reads them here, as they may change while the room
	// runs. A stepped room keeps those it was created with. They are guarded by simLock
	settings *types.RoomSettings
	// pendingSettings are settings the game master changed during a round of a match, which wait
	// for the next round (see applyPendingSettings), and nil while none wait. They are guarded by
	// simLock
	pendingSettings *types.RoomSettings
	// fullUpdateOwed says that the next update must be a full one, as it changed what full updates
	// alone carry, such as the settings. It is guarded by simLock
	fullUpdateOwed bool

	// episodeStart is the sim time of the stepped room's last reset, or of its creation: the lava of
	// a stepped room with sudden death begins to rise steppedLavaDelay after it. It is guarded by
	// simLock
	episodeStart time.Time
	// steppedLavaDelay is how long after each reset the lava of a stepped room with sudden death
	// begins to rise. It is set once during construction
	steppedLavaDelay time.Duration
	// creatorID is the ID of the player who created the room, the only one whose token may step a
	// stepped room. It is set once, before the room is added to the server
	creatorID string

	// siem sends the SIEM events of the room. It is set once during construction
	siem siemEvents
	// deathEvents limits the deaths that siem reports, also across resets. It is guarded by
	// simLock
	deathEvents deathEventLimit

	// creator is the client that created the room, and the zero value while the client
	// limits are off. It is an address, so it goes nowhere. It is set once during construction
	creator netip.Prefix
}

// lockedRand is a random source guarded by a mutex: *rand.Rand is not safe for
// concurrent use.
type lockedRand struct {
	mu   sync.Mutex
	rand *rand.Rand
}

func newLockedRand(seed int64) *lockedRand {
	return &lockedRand{rand: rand.New(rand.NewSource(seed))} //nolint:gosec // G404: gameplay randomness, not security-sensitive
}

// Intn returns a pseudo-random int in [0, n). n must be positive.
func (l *lockedRand) Intn(n int) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.rand.Intn(n)
}

// Shuffle puts n elements in a random order, with swap swapping two of them.
func (l *lockedRand) Shuffle(n int, swap func(i, j int)) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.rand.Shuffle(n, swap)
}

// Seed reseeds the random source.
func (l *lockedRand) Seed(seed int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.rand.Seed(seed)
}

// roomConfig collects the values RoomOptions can set.
type roomConfig struct {
	clock     game_objects.Clock
	stepClock *simclock.ManualClock
	seed      int64
	hasSeed   bool
	itemDrops bool
	// itemKinds are the kinds that drop, or every one if it is empty
	itemKinds []string
	// itemDropInterval is the wait for the next item, or 0 for the default one
	itemDropInterval time.Duration
	// roundsToWin makes a match room, unless it is 0
	roundsToWin int
	// mapRotation gives every round of a match room but the first a new map
	mapRotation bool
	// suddenDeath makes lava rise in the rounds of a match room, or in the episodes of a stepped
	// room
	suddenDeath bool
	// lavaDelay is how long after each reset the lava of a stepped room begins to rise
	lavaDelay time.Duration
	// disabledFeatures are the optional features that are off
	disabledFeatures []string
	// teams makes two teams play the rounds of a match room, or the episodes of a stepped room
	teams   bool
	siem    siemEvents
	creator netip.Prefix
	// now reads the wall clock, for the connections of the players
	now func() time.Time
}

// RoomOption customizes a GameRoom at construction.
type RoomOption func(*roomConfig)

// WithClock makes the room run its simulation on clock instead of a wall clock.
func WithClock(clock game_objects.Clock) RoomOption {
	return func(c *roomConfig) {
		c.clock = clock
	}
}

// AsStepped makes the room a stepped room: it runs on a new manual clock and
// advances only when stepped through the training step API. It overrides WithClock.
func AsStepped() RoomOption {
	return func(c *roomConfig) {
		c.stepClock = simclock.NewManualClock()
	}
}

// WithSeed seeds the room's random source, so that rooms built with the same seed,
// map and clock and fed the same inputs play out the same game. Without it a room
// seeds itself from real entropy.
func WithSeed(seed int64) RoomOption {
	return func(c *roomConfig) {
		c.seed = seed
		c.hasSeed = true
	}
}

// WithItemDrops makes items of the given kinds appear in the room during play, or of every
// kind if none is given. It does not check the kinds. A training room that is not stepped refuses
// it.
func WithItemDrops(kinds ...string) RoomOption {
	return func(c *roomConfig) {
		c.itemDrops = true
		c.itemKinds = kinds
	}
}

// WithItemDropInterval sets how long after the start of the room, or after the last item was
// taken, the next item appears. With 0 it is the default, constants.ItemDropIntervalSec. It
// has no effect in a room without item drops.
func WithItemDropInterval(interval time.Duration) RoomOption {
	return func(c *roomConfig) {
		c.itemDropInterval = interval
	}
}

// WithRounds makes the room a match room, where the first player to win roundsToWin
// rounds wins the match. With 0 the room is in free play.
func WithRounds(roundsToWin int) RoomOption {
	return func(c *roomConfig) {
		c.roundsToWin = roundsToWin
	}
}

// WithMapRotation gives every round of a match room but the first another map, drawn from
// every map of the server. The room's map is the map of its first round. It requires
// WithRounds, and that every map has the same canvas size.
func WithMapRotation() RoomOption {
	return func(c *roomConfig) {
		c.mapRotation = true
	}
}

// errMapRotationWithoutRounds is the error of creating a room with map rotation and no rounds.
var errMapRotationWithoutRounds = errors.New("map rotation requires rounds")

// WithSuddenDeath makes lava rise late in every round of a match room, and in a stepped room
// late in every episode, from its last reset. It has no effect in another room in free play.
func WithSuddenDeath() RoomOption {
	return func(c *roomConfig) {
		c.suddenDeath = true
	}
}

// WithLavaDelay sets how long after each reset the lava of a stepped room with sudden death begins
// to rise, in place of the lavaDelay of a round. It has no effect in any other room.
func WithLavaDelay(delay time.Duration) RoomOption {
	return func(c *roomConfig) {
		c.lavaDelay = delay
	}
}

// WithDisabledFeatures turns off the optional features named, from optionalFeatures. It does not
// check the names. A training room that is not stepped ignores it: it has every feature on.
func WithDisabledFeatures(names ...string) RoomOption {
	return func(c *roomConfig) {
		c.disabledFeatures = names
	}
}

// WithTeams makes two teams play, where nobody can harm a teammate: the rounds of a match room,
// where the last team standing wins a round, or the episodes of a stepped room. It requires
// WithRounds or AsStepped.
func WithTeams() RoomOption {
	return func(c *roomConfig) {
		c.teams = true
	}
}

// errTeamsWithoutRoundsOrStepped is the error of creating a room with teams that has no rounds and is not
// stepped.
var errTeamsWithoutRoundsOrStepped = errors.New("teams require rounds or a stepped room")

// withSIEMEvents makes the room report its deaths, won matches and leaves through siem.
// Whoever creates or removes the room, or adds a player, reports that.
func withSIEMEvents(siem siemEvents) RoomOption {
	return func(c *roomConfig) {
		c.siem = siem
	}
}

// withCreator makes the room count as one of the open rooms of a client.
func withCreator(client netip.Prefix) RoomOption {
	return func(c *roomConfig) {
		c.creator = client
	}
}

// NewGameRoom creates a new wall-clock game room with default tick configuration
func NewGameRoom(id string, name string, password string, roomCode string, mapType game_maps.MapType, opts ...RoomOption) (*GameRoom, error) {
	return NewGameRoomWithTickConfig(id, name, password, roomCode, mapType, nil, opts...)
}

// NewGameRoomWithTickConfig creates a new wall-clock game room with custom tick configuration
func NewGameRoomWithTickConfig(id string, name string, password string, roomCode string, mapType game_maps.MapType, tickConfig *TickConfig, opts ...RoomOption) (*GameRoom, error) {
	return NewGameRoomWithTrainingConfig(id, name, password, roomCode, mapType, tickConfig, nil, opts...)
}

// NewGameRoomWithTrainingConfig creates a new game room with training configuration.
//
// Tick rate precedence (highest to lowest):
//  1. tickConfig.TickInterval (explicit interval always wins)
//  2. tickConfig.TickMultiplier (explicit multiplier)
//  3. trainingOptions.TickMultiplier (training mode multiplier, only if no tickConfig set)
//  4. DefaultTickInterval (20ms, 1x speed)
//
// The room runs on a wall clock unless an option such as WithClock supplies another sim clock.
func NewGameRoomWithTrainingConfig(id string, name string, password string, roomCode string, mapType game_maps.MapType, tickConfig *TickConfig, trainingOptions *TrainingOptions, opts ...RoomOption) (*GameRoom, error) {
	config := roomConfig{clock: simclock.NewWallClock(), now: time.Now, lavaDelay: lavaDelay}
	for _, opt := range opts {
		opt(&config)
	}
	if config.stepClock != nil {
		config.clock = config.stepClock
	}
	if config.clock == nil {
		return nil, errors.New("room clock must not be nil")
	}
	training := trainingOptions != nil && trainingOptions.Enabled
	if config.itemDrops && training && config.stepClock == nil {
		return nil, errors.New("a training room that is not stepped cannot have item drops")
	}
	if config.mapRotation && config.roundsToWin <= 0 {
		return nil, errMapRotationWithoutRounds
	}
	if config.teams && config.roundsToWin <= 0 && config.stepClock == nil {
		return nil, errTeamsWithoutRoundsOrStepped
	}
	if !config.hasSeed {
		config.seed = rand.Int63() //nolint:gosec // G404: gameplay randomness, not security-sensitive
	}

	// Apply training tick multiplier only if no explicit tickConfig is provided
	effectiveTickConfig := tickConfig
	if trainingOptions != nil && trainingOptions.Enabled && trainingOptions.TickMultiplier > 0 {
		if effectiveTickConfig == nil {
			effectiveTickConfig = &TickConfig{}
		}
		// Only use training multiplier if tickConfig doesn't specify any tick rate
		if effectiveTickConfig.TickMultiplier == 0 && effectiveTickConfig.TickInterval == 0 {
			effectiveTickConfig.TickMultiplier = trainingOptions.TickMultiplier
		}
	}

	// Calculate tick interval from config
	tickInterval, tickMultiplier, err := calculateTickInterval(effectiveTickConfig)
	if err != nil {
		return nil, fmt.Errorf("invalid tick configuration: %v", err)
	}

	// Create and initialize the map, and in a room that is not a training room every other map
	// too, so that the settings can turn map rotation on or change the map later
	var baseMap game_maps.Map
	var rotation []game_maps.Map
	var rotationTypes []string
	if !training {
		rotation, rotationTypes, baseMap, err = loadRotation(mapType)
		if err != nil {
			return nil, fmt.Errorf("failed to create the maps of the rotation: %w", err)
		}
	} else {
		baseMap, err = game_maps.CreateMap(mapType)
		if err != nil {
			return nil, fmt.Errorf("failed to create map: %v", err)
		}
	}

	// Create spectator throttler for training mode
	var spectatorThrottler *SpectatorThrottler
	if trainingOptions != nil && trainingOptions.Enabled && tickMultiplier > 1 {
		spectatorThrottler = &SpectatorThrottler{
			// Initialize lastUpdate to far in the past to ensure the first call is not throttled
			lastUpdate:  time.Time{},
			minInterval: SpectatorMinUpdateInterval,
		}
	}

	// Create the room
	now := time.Now()
	room := &GameRoom{
		ID:                 id,
		name:               name,
		Password:           password,
		RoomCode:           roomCode,
		EventManager:       NewGameEventManager(),
		ObjectManager:      NewGameObjectManager(baseMap),
		LastUpdateTime:     now,
		Players:            make(map[string]*ConnectedPlayer),
		PlayerStats:        make(map[string]*PlayerStats),
		wrapPosition:       baseMap.WrapPosition,
		rotation:           rotation,
		rotationTypes:      rotationTypes,
		TickInterval:       tickInterval,
		TickMultiplier:     tickMultiplier,
		TrainingOptions:    trainingOptions,
		roomCreatedTime:    now,
		trainingStartTime:  config.clock.Now(),
		episodeStart:       config.clock.Now(),
		steppedLavaDelay:   config.lavaDelay,
		trainingKillCount:  0,
		trainingEpisode:    1,
		spectatorThrottler: spectatorThrottler,
		clock:              config.clock,
		spawnRand:          newLockedRand(config.seed),
		seeded:             config.hasSeed,
		stepClock:          config.stepClock,
		effects:            game_objects.NewRoomEffects(),
		teams:              config.teams,
		siem:               config.siem,
		creator:            config.creator,
		now:                config.now,
	}
	if config.itemDrops {
		room.itemDrops = newItemDrops(config.itemKinds, config.itemDropInterval, config.clock.Now())
	}

	if config.roundsToWin > 0 {
		room.match = newMatch(config.roundsToWin, config.suddenDeath, config.teams)
		room.matchRoom.Store(true)
	}
	if !training || config.stepClock != nil {
		room.settings = newRoomSettings(&config)
	}

	// Initialize map objects
	for _, object := range baseMap.GetOrderedObjects() {
		room.EventManager.SubscribeToAll(object)
	}

	return room, nil
}

// loadRotation reads every map of the server, and returns them with their types, as mapType on
// POST /api/createGame names them, and the one of mapType, which the room starts on. That one
// may be a map that is not shipped, and then it is not in the rotation. Every map
// must have the same canvas size, as the players and arrows of a room wrap to one.
func loadRotation(mapType game_maps.MapType) ([]game_maps.Map, []string, game_maps.Map, error) {
	metadata, err := game_maps.GetAllMapsMetadata()
	if err != nil {
		return nil, nil, nil, err
	}
	var rotation []game_maps.Map
	var mapTypes []string
	var first game_maps.Map
	for _, md := range metadata {
		gameMap, err := game_maps.CreateMap(md.MapType)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("failed to create map %s: %w", md.MapType, err)
		}
		if md.MapType == mapType {
			first = gameMap
		}
		rotation = append(rotation, gameMap)
		mapTypes = append(mapTypes, strings.TrimSuffix(strings.TrimPrefix(string(md.MapType), "meta/"), ".json"))
	}
	if first == nil {
		// Not a shipped map, such as the tests' flat one. A request cannot name it (IsValidMapType)
		if first, err = game_maps.CreateMap(mapType); err != nil {
			return nil, nil, nil, fmt.Errorf("unknown map %s: %w", mapType, err)
		}
	}
	if err := checkOneCanvasSize(append([]game_maps.Map{first}, rotation...)); err != nil {
		return nil, nil, nil, err
	}
	return rotation, mapTypes, first, nil
}

// mapOfType returns the room's map of the type given, as mapType on POST /api/createGame names it,
// or nil if it has none. It reads only what is set during construction, so it needs no lock.
func (r *GameRoom) mapOfType(mapType string) game_maps.Map {
	if i := slices.Index(r.rotationTypes, mapType); i >= 0 {
		return r.rotation[i]
	}
	return nil
}

// checkOneCanvasSize returns an error if the maps differ in their canvas size.
func checkOneCanvasSize(maps []game_maps.Map) error {
	for _, gameMap := range maps[1:] {
		wantX, wantY := maps[0].GetCanvasSize()
		if x, y := gameMap.GetCanvasSize(); x != wantX || y != wantY {
			return fmt.Errorf("map %q is %dx%d px, but %q is %dx%d px", gameMap.GetName(), x, y, maps[0].GetName(), wantX, wantY)
		}
	}
	return nil
}

// changeMap puts a map drawn with the room's random source in place of the current one: any but
// the current one, all equally likely. It does nothing while the settings have map rotation off.
// The caller must hold simLock.
func (r *GameRoom) changeMap() {
	if len(r.rotation) < 2 || r.settings == nil || !r.settings.MapRotation {
		return
	}
	current := r.currentMap()
	others := slices.DeleteFunc(slices.Clone(r.rotation), func(gameMap game_maps.Map) bool {
		return gameMap == current
	})
	r.setMap(others[r.spawnRand.Intn(len(others))])
}

// setMap puts next in place of the current map, unless it is the current one. The old map's blocks
// leave the room with their event subscriptions, and the new map's enter. The players stay where
// they are: the caller places them. The caller must hold simLock.
func (r *GameRoom) setMap(next game_maps.Map) {
	current := r.currentMap()
	if next == current {
		return
	}
	for _, object := range current.GetOrderedObjects() {
		r.EventManager.UnsubscribeAll(object.GetID())
	}
	r.ObjectManager.setMap(next)
	for _, object := range next.GetOrderedObjects() {
		r.EventManager.SubscribeToAll(object)
	}
}

// chooseMap puts the map the game master chose in place of the current one at once, and starts
// over on it: the arrows and the item go, and every player is placed, alive, at one of its spawn
// locations. In a match room the next round starts on it too, also with map rotation on. The
// caller must hold simLock.
func (r *GameRoom) chooseMap(next game_maps.Map) {
	r.setMap(next)
	r.restartPlayers()
	if r.match != nil {
		r.nextRoundMap = next
	}
}

// MaxRoomPlayers is the most players and spectators that a room holds together. The cost of a
// room grows faster than its players.
const MaxRoomPlayers = 16

// errRoomFull is the error of AddPlayer for a room that holds MaxRoomPlayers.
var errRoomFull = errors.New("room is full")

// errPlayerExists is the error of AddPlayer for a player that is already in the room.
var errPlayerExists = errors.New("player is already in the room")

// errTeamNeedsSteppedTeams is the error of addPlayer for a team asked for in a room that is not a
// stepped room with teams, where who joins cannot choose a team.
var errTeamNeedsSteppedTeams = errors.New("team requires a stepped room with teams")

// AddPlayer adds a connected player to the game room, unless it is there already or the room
// is full. In a room with teams a player goes to the smaller team.
func (r *GameRoom) AddPlayer(playerID string, player *ConnectedPlayer) error {
	return r.addPlayer(playerID, player, game_objects.NoTeam)
}

// addPlayer is AddPlayer for a player that asks for team, 1 or 2, or for no team with NoTeam,
// which puts it on the smaller team of a room with teams. Only a stepped room with teams takes a
// team; any other room refuses it, and adds nobody.
func (r *GameRoom) addPlayer(playerID string, player *ConnectedPlayer, team int) error {
	r.simLock.Lock()
	defer r.simLock.Unlock()
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	if team != game_objects.NoTeam && (!r.teams || !r.IsStepped()) {
		return errTeamNeedsSteppedTeams
	}
	// Check if player already exists
	if _, exists := r.Players[playerID]; exists {
		return errPlayerExists
	}
	if len(r.Players) >= MaxRoomPlayers {
		return errRoomFull
	}

	// Add player to the room. It has no connection yet
	player.joinedAt = time.Now()
	player.connected = false
	player.lostConnectionAt = r.now()
	r.Players[playerID] = player

	if player.IsSpectator {
		log.Printf("Added spectator %s to room %s", player.ID, r.ID)
		return nil
	}
	r.PlayerStats[playerID] = &PlayerStats{}
	r.addObject(r.newPlayerObject(player, team))
	log.Printf("Added player %s to room %s", player.ID, r.ID)
	return nil
}

// newPlayerObject returns the player object that a join gives player, which the caller adds to the
// room: on team, or with NoTeam on the smaller team of a room with teams, and in a match dead until
// the next round. The caller must hold simLock and LockObject.
func (r *GameRoom) newPlayerObject(player *ConnectedPlayer, team int) *game_objects.PlayerGameObject {
	// Use room's configured respawn time (which may be 0 for training mode instant respawn)
	respawnTime := r.GetRespawnTimeSec()
	getRespawnLocation := func() (float64, float64) {
		return r.spawnLocation(append(r.livingPlayerPositions(player.ID), r.minePositions()...))
	}
	gameObject := game_objects.NewPlayerGameObjectWithRespawnTime(player.ID, player.Name, player.Token, getRespawnLocation, r.wrapPosition, respawnTime, r.clock)
	gameObject.SetRoomEffects(r.effects)
	if r.teams {
		// Who joins goes to the team it asked for, or else to the smaller team, also during a
		// match
		if team == game_objects.NoTeam {
			team = r.smallerTeam()
		}
		gameObject.SetTeam(team)
	}
	// The rule follows the room's mode at each death, also after a switch
	gameObject.SetRespawnCondition(r.respawns)
	if r.match != nil && !r.match.waiting() {
		// A player who joins during a match waits for the next round
		gameObject.StartDead()
	}
	return gameObject
}

// respawns reports whether a player that dies now respawns: in a match room only while it waits for
// a second player, as in a match a dead player stays dead until the next round, and in free play
// always, but in a training room that keeps the dead dead until its reset. It reads the room's mode
// at each death, so the rule of every player follows a switch between free play and a match. A
// death happens in an event, so the caller holds simLock.
func (r *GameRoom) respawns() bool {
	if r.match != nil {
		return r.match.waiting()
	}
	return r.TrainingOptions == nil || !r.TrainingOptions.Enabled || !r.TrainingOptions.DisableRespawn
}

// isSpectator reports whether playerID is a spectator of the room.
func (r *GameRoom) isSpectator(playerID string) bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	player, exists := r.Players[playerID]
	return exists && player.IsSpectator
}

// isFull reports whether AddPlayer would refuse a new player now. Only AddPlayer decides, as
// others may join or leave in between.
func (r *GameRoom) isFull() bool {
	return r.GetNumberOfConnectedPlayers() >= MaxRoomPlayers
}

func (r *GameRoom) GetPlayer(playerID string) (*ConnectedPlayer, bool) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	player, exists := r.Players[playerID]
	return player, exists
}

// RemovePlayer removes a player from the game room. When it is the game master, the role
// passes on in the same step.
func (r *GameRoom) RemovePlayer(playerID string) {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	r.removePlayerObject(playerID)

	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	// Two connections of a player can both remove it
	if _, exists := r.Players[playerID]; exists {
		delete(r.Players, playerID)
		r.siem.playerLeft(r, playerID)
		r.updateGameMasterLocked(r.now())
	}
}

// removePlayerObject takes the player object of playerID, if it has one, out of the game, as a
// leave does: with its team, its wins and its item vote, and the match ends if one side is left.
// The caller must hold simLock, and not LockObject.
func (r *GameRoom) removePlayerObject(playerID string) {
	// The manager keeps a nil entry for a removed object and reports it as existing, so only nil
	// tells that it is already gone
	playerObject, _ := r.ObjectManager.GetObject(playerID)
	if playerObject != nil {
		r.removeObject(playerObject)
		r.playerLeftMatch(playerID)
	}
	// The vote of a player that left does not count
	if r.itemDrops != nil {
		r.itemDrops.forget(playerID)
	}
}

// GetAllGameObjectStates returns the state of all game objects in the room
func (r *GameRoom) GetAllGameObjectStates() map[string]map[string]interface{} {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	return r.ObjectManager.GetAllStates()
}

// getTimedObjectStatesFor returns the states of all game objects as viewer may see them, where
// other players that are cloaked are hidden, with the sim time, in milliseconds, at which they
// were read.
func (r *GameRoom) getTimedObjectStatesFor(viewer *ConnectedPlayer) (map[string]map[string]interface{}, int64) {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	states := r.ObjectManager.GetAllStates()
	if !viewer.IsSpectator {
		hidden := r.cloakedStates()
		delete(hidden, viewer.ID)
		states = types.HideCloaked(states, hidden)
	}
	return states, r.SimTimeMs()
}

// cloakedStates returns what the other players get in place of the state of each cloaked
// player, by its ID. The caller must hold simLock, and must read the true states in the same
// hold.
func (r *GameRoom) cloakedStates() map[string]map[string]interface{} {
	cloaked := make(map[string]map[string]interface{})
	for _, player := range r.playerObjects() {
		if state, isCloaked := player.CloakedState(); isCloaked {
			cloaked[player.GetID()] = state
		}
	}
	return cloaked
}

// playerByToken returns the player or spectator of this room that a token belongs to, or nil
// if there is none (thread-safe).
func (r *GameRoom) playerByToken(token string) *ConnectedPlayer {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	for _, player := range r.Players {
		if player.Token == token {
			return player
		}
	}
	return nil
}

// IsPlayerTokenValid checks if the given token belongs to a player in this room (thread-safe)
func (r *GameRoom) IsPlayerTokenValid(token string) bool {
	return r.playerByToken(token) != nil
}

// Handle processes a batch of events and returns the game objects whose state has changed.
// The caller must hold simLock; applyEvent does, and also counts what the events raise.
func (r *GameRoom) Handle(events []*game_objects.GameEvent) *HandleEventResult {
	result := &HandleEventResult{
		UpdatedObjects: make(map[string]game_objects.GameObject),
		Events:         make([]*game_objects.GameEvent, 0),
	}
	roomObjects := r.ObjectManager.GetAllObjects()
	handleResults := r.EventManager.Handle(events, roomObjects)

	// Add updated objects
	maps.Copy(result.UpdatedObjects, handleResults.UpdatedObjects)

	// Add raised events
	result.Events = append(result.Events, handleResults.Events...)

	// Once every object has moved, let black holes pull, let jump pads throw, check the players
	// against each other, resolve bombs and mines, set off or pass on hot potatoes, let spikes and
	// the lava of a match with sudden death kill, let the landings of giants shake, apply swaps and
	// blinks, hand back recall arrows, and let magnets pull. Black holes come first, as they move
	// players and arrows, and jump pads next, at the place a pull left a player. Hot potatoes
	// come after the stomps, bombs and mines, so that the dead get none. Spikes and the lava come
	// after them, so that a kill in the same tick counts. Shakes come after every death, and before
	// anybody is moved away.
	// Swaps and blinks move players and come after every death, so that nobody is moved who died in
	// this tick. So do recall arrows: only the living get one back. Magnets come last, and pull
	// arrows to where their holders are by then
	if slices.ContainsFunc(events, func(e *game_objects.GameEvent) bool { return e.EventType == game_objects.EventGameTick }) {
		// Crumbling platforms go and come back before all of that, so that the rest of the tick sees
		// the ground as it is now and none of the arrows that went with a platform
		crumbled, crumbleEvents := game_objects.ResolveCrumbles(r.ID, roomObjects, r.clock.Now(), !r.featureOff(FeatureCrumblingPlatforms))
		for _, object := range crumbled {
			result.UpdatedObjects[object.GetID()] = object
		}
		result.Events = append(result.Events, crumbleEvents...)
		for _, object := range game_objects.ResolveBlackHoles(roomObjects) {
			result.UpdatedObjects[object.GetID()] = object
		}
		if !r.featureOff(FeatureJumpPads) {
			thrown, padEvents := game_objects.ResolveJumpPads(r.ID, roomObjects)
			for _, player := range thrown {
				result.UpdatedObjects[player.GetID()] = player
			}
			result.Events = append(result.Events, padEvents...)
		}
		players, stompEvents := game_objects.ResolveStomps(r.ID, roomObjects)
		for _, player := range players {
			result.UpdatedObjects[player.GetID()] = player
		}
		result.Events = append(result.Events, stompEvents...)
		blasted, blastEvents := game_objects.ResolveBlasts(r.ID, roomObjects)
		for _, object := range blasted {
			result.UpdatedObjects[object.GetID()] = object
		}
		result.Events = append(result.Events, blastEvents...)
		heated, potatoEvents := game_objects.ResolveHotPotatoes(r.ID, roomObjects)
		for _, object := range heated {
			result.UpdatedObjects[object.GetID()] = object
		}
		result.Events = append(result.Events, potatoEvents...)
		if !r.featureOff(FeatureSpikes) {
			spiked, spikeEvents := game_objects.ResolveSpikes(r.ID, roomObjects)
			for _, player := range spiked {
				result.UpdatedObjects[player.GetID()] = player
			}
			result.Events = append(result.Events, spikeEvents...)
		}
		burnt, lavaEvents := r.resolveLava(roomObjects)
		for _, player := range burnt {
			result.UpdatedObjects[player.GetID()] = player
		}
		result.Events = append(result.Events, lavaEvents...)
		for _, player := range game_objects.ResolveShakes(roomObjects) {
			result.UpdatedObjects[player.GetID()] = player
		}
		swapped, swapEvents := game_objects.ResolveSwaps(r.ID, roomObjects)
		for _, object := range swapped {
			result.UpdatedObjects[object.GetID()] = object
		}
		result.Events = append(result.Events, swapEvents...)
		blinked, blinkEvents := game_objects.ResolveBlinks(r.ID, roomObjects)
		for _, object := range blinked {
			result.UpdatedObjects[object.GetID()] = object
		}
		result.Events = append(result.Events, blinkEvents...)
		for _, object := range game_objects.ResolveRecalls(roomObjects) {
			result.UpdatedObjects[object.GetID()] = object
		}
		for _, object := range game_objects.ResolveMagnets(roomObjects) {
			result.UpdatedObjects[object.GetID()] = object
		}
		if drop := r.nextItemDrop(); drop != nil {
			result.Events = append(result.Events, drop)
		}
	}

	// Handle object related (e.g. created/destroyed) events
	for _, e := range result.Events {
		managerHandleResults, err := r.ObjectManager.HandleEvent(e)
		if err != nil {
			log.Printf("ObjectManager failed to handle event: %v", err)
			continue
		}
		for k, v := range managerHandleResults.AddedObjects {
			r.EventManager.SubscribeToAll(v)
			result.UpdatedObjects[k] = v
		}
		for k, v := range managerHandleResults.RemovedObjects {
			r.EventManager.UnsubscribeAll(k)
			result.UpdatedObjects[k] = v
		}
	}

	return result
}

func (r *GameRoom) addObject(object game_objects.GameObject) {
	r.ObjectManager.AddObject(object)
	r.EventManager.SubscribeToAll(object)
}

func (r *GameRoom) removeObject(object game_objects.GameObject) {
	r.ObjectManager.RemoveObject(object.GetID())
	r.EventManager.UnsubscribeAll(object.GetID())
}

func (r *GameRoom) GetNumberOfConnectedPlayers() int {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	return len(r.Players)
}

// hasPeople reports whether a player or spectator that is no bot player is in the room.
func (r *GameRoom) hasPeople() bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	for _, player := range r.Players {
		if !player.IsBot {
			return true
		}
	}
	return false
}

// botsJoinedBefore returns the IDs of the bot players that joined the room before a time.
func (r *GameRoom) botsJoinedBefore(before time.Time) []string {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	var ids []string
	for id, player := range r.Players {
		if player.IsBot && player.joinedAt.Before(before) {
			ids = append(ids, id)
		}
	}
	return ids
}

func NewGameWithPlayer(roomName string, playerName string, mapType game_maps.MapType) (*GameRoom, *ConnectedPlayer, error) {
	return NewGameWithPlayerAndTickConfig(roomName, playerName, mapType, nil)
}

func NewGameWithPlayerAndTickConfig(roomName string, playerName string, mapType game_maps.MapType, tickConfig *TickConfig) (*GameRoom, *ConnectedPlayer, error) {
	return NewGameWithPlayerAndTrainingConfig(roomName, playerName, mapType, tickConfig, nil)
}

func NewGameWithPlayerAndTrainingConfig(roomName string, playerName string, mapType game_maps.MapType, tickConfig *TickConfig, trainingOptions *TrainingOptions, opts ...RoomOption) (*GameRoom, *ConnectedPlayer, error) {
	// Generate room ID, password, and room code
	roomID := uuid.New().String()
	password := util.GeneratePassword()
	roomCode := util.GenerateRoomCode()

	// Create player
	playerID := uuid.New().String()
	playerToken := uuid.New().String()

	// Create room with training config
	room, err := NewGameRoomWithTrainingConfig(roomID, roomName, password, roomCode, mapType, tickConfig, trainingOptions, opts...)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create room: %v", err)
	}

	// Create player
	player := &ConnectedPlayer{
		ID:    playerID,
		Name:  playerName,
		Token: playerToken,
	}

	// Add player to room. The creator is its game master
	if err := room.AddPlayer(player.ID, player); err != nil {
		return nil, nil, fmt.Errorf("failed to add player to room: %w", err)
	}
	room.setGameMaster(player.ID)
	room.creatorID = player.ID
	return room, player, nil
}

// errWrongRoomPassword is the error of AddPlayerToGame for a wrong room password.
var errWrongRoomPassword = errors.New("invalid room password")

func AddPlayerToGame(room *GameRoom, playerName string, roomPassword string, isSpectator bool) (*ConnectedPlayer, error) {
	return joinWithPassword(room, roomPassword, &ConnectedPlayer{Name: playerName, IsSpectator: isSpectator}, game_objects.NoTeam)
}

// AddBotToGame adds a bot player to a room.
func AddBotToGame(room *GameRoom, playerName string, roomPassword string) (*ConnectedPlayer, error) {
	return joinWithPassword(room, roomPassword, &ConnectedPlayer{Name: playerName, IsBot: true}, game_objects.NoTeam)
}

// joinWithPassword gives a new player its ID and token, and adds it to a room if the password
// is right, on team as addPlayer takes it.
func joinWithPassword(room *GameRoom, roomPassword string, player *ConnectedPlayer, team int) (*ConnectedPlayer, error) {
	if room.Password != strings.ToUpper(roomPassword) {
		return nil, errWrongRoomPassword
	}

	player.ID = uuid.New().String()
	player.Token = uuid.New().String()

	// Add player to room
	if err := room.addPlayer(player.ID, player, team); err != nil {
		return nil, fmt.Errorf("failed to add player to room: %w", err)
	}

	return player, nil
}

// nextSpectatorList returns the names of the room's spectators and the number of this list, which
// grows with each one of the room, from 1. Both are taken in one hold, so of two lists the one
// with the higher number is newer.
func (r *GameRoom) nextSpectatorList() ([]string, int64) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	r.spectatorsSeq++
	spectators := make([]string, 0)
	for _, player := range r.Players {
		if player.IsSpectator {
			spectators = append(spectators, player.Name)
		}
	}
	return spectators, r.spectatorsSeq
}

// StartTickLoop starts the per-room tick goroutine.
// If the tick loop is already running, or the room is a stepped room, this method does nothing.
func (r *GameRoom) StartTickLoop(callback func(*GameRoom, *game_objects.GameEvent)) {
	if r.tickStopChan != nil || r.IsStepped() {
		return // Already running, or advanced only by steps
	}
	r.tickCallback = callback
	r.tickStopChan = make(chan struct{})
	r.tickWg.Add(1)
	go func() {
		defer r.tickWg.Done()
		ticker := time.NewTicker(r.TickInterval)
		defer ticker.Stop()

		for {
			select {
			case <-ticker.C:
				if r.tickCallback != nil {
					r.tickCallback(r, game_objects.NewGameEvent(
						r.ID,
						game_objects.EventGameTick,
						nil,
						1,
						nil,
					))
				}
			case <-r.tickStopChan:
				return
			}
		}
	}()
}

// StopTickLoop stops the per-room tick goroutine and waits for it to complete.
// This method is idempotent and safe to call multiple times.
func (r *GameRoom) StopTickLoop() {
	if r.tickStopChan != nil {
		close(r.tickStopChan)
		r.tickWg.Wait()
		r.tickStopChan = nil // Prevent double-close panic
	}
}

// IncrementKillCount increments the training kill counter and returns the new count.
// This should be called when a player dies during training mode.
func (r *GameRoom) IncrementKillCount() int {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	r.trainingKillCount++
	return r.trainingKillCount
}

// GetKillCount returns the current training kill count.
func (r *GameRoom) GetKillCount() int {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	return r.trainingKillCount
}

// GetTrainingElapsedSeconds returns the sim time elapsed since the current episode started, in seconds.
func (r *GameRoom) GetTrainingElapsedSeconds() float64 {
	r.LockObject.Lock()
	start := r.trainingStartTime
	r.LockObject.Unlock()
	return r.clock.Now().Sub(start).Seconds()
}

// IsTrainingComplete checks if training completion conditions have been met.
// Returns true if either max kills or max duration has been reached.
func (r *GameRoom) IsTrainingComplete() bool {
	if r.TrainingOptions == nil || !r.TrainingOptions.Enabled {
		return false
	}

	// Check max kills - requires lock since trainingKillCount is modified during gameplay
	if r.TrainingOptions.MaxKills > 0 {
		r.LockObject.Lock()
		killCount := r.trainingKillCount
		r.LockObject.Unlock()
		if killCount >= r.TrainingOptions.MaxKills {
			return true
		}
	}

	// Check max duration, measured in sim time
	if r.TrainingOptions.MaxGameDurationSec > 0 {
		elapsed := r.GetTrainingElapsedSeconds()
		if int(elapsed) >= r.TrainingOptions.MaxGameDurationSec {
			return true
		}
	}

	return false
}

// IsTrainingMode returns true if the room is in training mode.
func (r *GameRoom) IsTrainingMode() bool {
	return r.TrainingOptions != nil && r.TrainingOptions.Enabled
}

// RecordKill increments the kill count for the specified player.
// This should be called when a player kills another player.
func (r *GameRoom) RecordKill(playerID string) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	if stats, exists := r.PlayerStats[playerID]; exists {
		stats.Kills++
	}
}

// RecordDeath increments the death count for the specified player.
// This should be called when a player dies.
func (r *GameRoom) RecordDeath(playerID string) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	if stats, exists := r.PlayerStats[playerID]; exists {
		stats.Deaths++
	}
}

// RecordSelfKill counts a death of the specified player that it caused itself. RecordDeath
// counts the death.
func (r *GameRoom) RecordSelfKill(playerID string) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	if stats, exists := r.PlayerStats[playerID]; exists {
		stats.SelfKills++
	}
}

// GetPlayerStats returns the stats for a specific player (thread-safe copy).
func (r *GameRoom) GetPlayerStats(playerID string) (*PlayerStats, bool) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	if stats, exists := r.PlayerStats[playerID]; exists {
		return r.copyStats(playerID, stats), true
	}
	return nil, false
}

// copyStats returns a copy of a player's entry in PlayerStats with the action counts of
// its game object, which are zero once the player has left the room. The caller must hold
// LockObject.
func (r *GameRoom) copyStats(playerID string, stats *PlayerStats) *PlayerStats {
	result := *stats
	if obj, exists := r.ObjectManager.GetObject(playerID); exists {
		if player, ok := obj.(*game_objects.PlayerGameObject); ok {
			result.ActionCounts = player.ActionCounts()
		}
	}
	return &result
}

// GetAllPlayerStats returns a copy of all player stats (thread-safe).
func (r *GameRoom) GetAllPlayerStats() map[string]*PlayerStats {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	result := make(map[string]*PlayerStats, len(r.PlayerStats))
	for playerID, stats := range r.PlayerStats {
		result[playerID] = r.copyStats(playerID, stats)
	}
	return result
}

// PlayerStatsWithName combines player stats with player name for API responses.
type PlayerStatsWithName struct {
	PlayerID   string
	PlayerName string
	Kills      int
	Deaths     int
}

// GetAllPlayerStatsWithNames returns stats and names for all players atomically (thread-safe).
// This ensures consistency between stats and player names in a single lock operation.
func (r *GameRoom) GetAllPlayerStatsWithNames() map[string]*PlayerStatsWithName {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	result := make(map[string]*PlayerStatsWithName, len(r.PlayerStats))
	for playerID, stats := range r.PlayerStats {
		playerName := ""
		if player, ok := r.Players[playerID]; ok {
			playerName = player.Name
		}
		result[playerID] = &PlayerStatsWithName{
			PlayerID:   playerID,
			PlayerName: playerName,
			Kills:      stats.Kills,
			Deaths:     stats.Deaths,
		}
	}
	return result
}

// Reset resets the game state for a new training episode.
// This resets all players to initial positions and clears all non-player objects (arrows, etc.).
// Connected players and spectators remain in the room.
func (r *GameRoom) Reset() {
	r.reset(nil)
	log.Printf("Game room %s has been reset", r.ID)
}

// reset resets the room for a new episode without logging. When seed is not nil
// the spawn random source is reseeded first, so the episode's spawn locations
// depend only on the seed.
func (r *GameRoom) reset(seed *int64) {
	r.simLock.Lock()
	defer r.simLock.Unlock()
	r.resetLocked(seed)
}

// errResetMatch is the error of resetFreePlay in a match room: any player may ask for a reset, and
// in a match it would undo a lost round.
var errResetMatch = errors.New("a room with rounds cannot be reset")

// resetFreePlay resets the room as Reset does, unless it is a match room, also one with a switch to
// free play that waits for the next round. The check of the mode and the reset are one hold of
// simLock, so a switch cannot come in between.
func (r *GameRoom) resetFreePlay() error {
	r.simLock.Lock()
	defer r.simLock.Unlock()
	if r.match != nil {
		return errResetMatch
	}
	r.resetLocked(nil)
	log.Printf("Game room %s has been reset", r.ID)
	return nil
}

// resetLocked is reset for a caller that holds simLock.
func (r *GameRoom) resetLocked(seed *int64) {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	if seed != nil {
		r.spawnRand.Seed(*seed)
	}

	r.restartPlayers()

	// Reset training kill count if in training mode
	r.trainingKillCount = 0

	// Increment episode counter for training mode
	r.trainingEpisode++

	// Reset training start time for a new episode, and the lava's clock
	r.trainingStartTime = r.clock.Now()
	r.episodeStart = r.trainingStartTime

	r.clearPlayerStats()
}

// clearPlayerStats sets every player's kills, deaths, self-kills and action counts to 0. The caller must
// hold simLock and LockObject.
func (r *GameRoom) clearPlayerStats() {
	for playerID := range r.PlayerStats {
		r.PlayerStats[playerID] = &PlayerStats{Kills: 0, Deaths: 0}
	}
	for _, player := range r.playerObjects() {
		player.ClearActionCounts()
	}
}

// restartPlayers clears the arrows and everything else that is not a player, puts back the
// crumbling platforms of the map, ends the effects of room items, starts the wait for the next
// item again, and puts each player, alive and in its initial state, at a spawn location. The
// caller must hold simLock.
func (r *GameRoom) restartPlayers() {
	// Clear all non-player objects (arrows, items, etc.) and drop their subscriptions
	for _, id := range r.ObjectManager.ClearNonPlayerObjects() {
		r.EventManager.UnsubscribeAll(id)
	}
	for _, object := range r.currentMap().GetOrderedObjects() {
		if crumble, ok := object.(*game_objects.CrumbleGameObject); ok {
			crumble.Restore()
		}
	}
	r.effects.Clear()
	if r.itemDrops != nil {
		r.itemDrops.restart(r.clock.Now())
	}

	// Place the players in the order they joined, so that a seeded reset hands out the
	// same spawn locations every time. Only the players placed here occupy a location:
	// where the others stood before must not affect the draw.
	var placed []game_maps.Coords
	for _, player := range r.playerObjects() {
		x, y := r.spawnLocation(placed)
		player.Reset(x, y)
		placed = append(placed, game_maps.Coords{X: x, Y: y})
	}
}

// GetRespawnTimeSec returns the respawn time for this room.
// Returns 0 if training mode has instant respawn enabled, otherwise returns the default.
func (r *GameRoom) GetRespawnTimeSec() float64 {
	if r.TrainingOptions != nil && r.TrainingOptions.Enabled && r.TrainingOptions.DisableRespawnTimer {
		return 0.0
	}
	return constants.PlayerRespawnTimeSec
}

// ShouldThrottleSpectatorUpdate checks if a spectator update should be skipped.
// Returns true if the update should be throttled (skipped), false if it should be sent.
// For non-training rooms or rooms without a throttler, always returns false.
// This method is thread-safe.
func (r *GameRoom) ShouldThrottleSpectatorUpdate() bool {
	if r.spectatorThrottler == nil {
		return false
	}
	r.spectatorThrottler.mu.Lock()
	defer r.spectatorThrottler.mu.Unlock()
	if time.Since(r.spectatorThrottler.lastUpdate) < r.spectatorThrottler.minInterval {
		return true
	}
	r.spectatorThrottler.lastUpdate = time.Now()
	return false
}

// HasSpectators returns true if the room has at least one spectator.
func (r *GameRoom) HasSpectators() bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	for _, player := range r.Players {
		if player.IsSpectator {
			return true
		}
	}
	return false
}

// GetTrainingEpisode returns the current training episode number.
func (r *GameRoom) GetTrainingEpisode() int {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	return r.trainingEpisode
}

// nextUpdateSeq returns the number of the next update of the room. The caller must hold
// simLock, and must read the states the update carries in the same hold.
func (r *GameRoom) nextUpdateSeq() int64 {
	r.updateSeq++
	return r.updateSeq
}

// trainingInfo returns the training state that goes into an update, or nil for a room
// that is not in training mode.
func (r *GameRoom) trainingInfo() *types.TrainingStateInfo {
	if !r.IsTrainingMode() {
		return nil
	}
	return &types.TrainingStateInfo{
		Episode:        r.GetTrainingEpisode(),
		TotalKills:     r.GetKillCount(),
		ElapsedTime:    r.GetTrainingElapsedSeconds(),
		TickMultiplier: r.TickMultiplier,
	}
}

// GetSpectatorCount returns the number of spectators in the room.
func (r *GameRoom) GetSpectatorCount() int {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	count := 0
	for _, player := range r.Players {
		if player.IsSpectator {
			count++
		}
	}
	return count
}

// GetPlayerCount returns the number of non-spectator players in the room.
func (r *GameRoom) GetPlayerCount() int {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()
	count := 0
	for _, player := range r.Players {
		if !player.IsSpectator {
			count++
		}
	}
	return count
}

// spawnLocation picks one of the map's spawn locations with the room's random
// source, uniformly among those no occupant is within SpawnOccupiedDistancePx of,
// or among all of them when every one is occupied.
func (r *GameRoom) spawnLocation(occupants []game_maps.Coords) (float64, float64) {
	locations := r.currentMap().GetRespawnLocations()
	free := make([]*game_maps.Coords, 0, len(locations))
	for _, location := range locations {
		occupied := slices.ContainsFunc(occupants, func(occupant game_maps.Coords) bool {
			return math.Hypot(occupant.X-location.X, occupant.Y-location.Y) <= constants.SpawnOccupiedDistancePx
		})
		if !occupied {
			free = append(free, location)
		}
	}
	if len(free) == 0 {
		free = locations
	}
	location := free[r.spawnRand.Intn(len(free))]
	return location.X, location.Y
}

// livingPlayerPositions returns the positions of the living players other than
// exceptID, as of the last event each one handled. A join calls it with LockObject
// held and a respawn with the player's eventMutex held, so it must not take
// LockObject or call GetState, which waits for a player's event: two players
// respawning at once would wait for each other.
func (r *GameRoom) livingPlayerPositions(exceptID string) []game_maps.Coords {
	var positions []game_maps.Coords
	for _, id := range r.ObjectManager.GetPlayerIDs() {
		if id == exceptID {
			continue
		}
		obj, _ := r.ObjectManager.GetObject(id)
		if obj == nil {
			continue // Removed since the IDs were read
		}
		player, ok := obj.(*game_objects.PlayerGameObject)
		if !ok {
			continue
		}
		if x, y, alive := player.Location(); alive {
			positions = append(positions, game_maps.Coords{X: x, Y: y})
		}
	}
	return positions
}

// minePositions returns where the landed mines lie. A respawn calls it like
// livingPlayerPositions, so the same limits on locks apply.
func (r *GameRoom) minePositions() []game_maps.Coords {
	var positions []game_maps.Coords
	for _, obj := range r.ObjectManager.GetAllObjects() {
		arrow, ok := obj.(*game_objects.ArrowGameObject)
		if !ok {
			continue
		}
		if x, y, landed := arrow.LandedMine(); landed {
			positions = append(positions, game_maps.Coords{X: x, Y: y})
		}
	}
	return positions
}

// IsStepped reports whether the room is a stepped room, one that advances only
// through the training step API.
func (r *GameRoom) IsStepped() bool {
	return r.stepClock != nil
}

// SimTimeMs returns the room's sim clock reading in milliseconds since the Unix
// epoch. For a stepped room that is the sim time it has been stepped through.
func (r *GameRoom) SimTimeMs() int64 {
	return r.clock.Now().UnixMilli()
}

// steppedState is what a training step result carries of a room's simulation, read in one hold
// of simLock.
type steppedState struct {
	// objectStates are the true states
	objectStates map[string]map[string]interface{}
	// roomEffects are the acting room effects, each with its end in sim ms, or nil
	roomEffects map[string]float64
	// lava is how the lava rises, while the room has sudden death, or nil
	lava *types.LavaInfo
	// cloaked is the hidden state of each cloaked player, by its ID, or nil
	cloaked map[string]map[string]interface{}
}

// stepObjects says which objects' states a training step result carries.
type stepObjects int

const (
	// changingObjects are the players, arrows, items and every crumbling platform, leaving out
	// the blocks, jump pads and spikes, which never change: what a step that is not a reset carries
	changingObjects stepObjects = iota
	// allObjects are every object of the room, the map's included: what a reset step carries
	allObjects
)

// getSteppedState returns what a training step result carries of the room, with the states of
// the objects given.
func (r *GameRoom) getSteppedState(objects stepObjects) steppedState {
	r.simLock.Lock()
	defer r.simLock.Unlock()

	var states map[string]map[string]interface{}
	if objects == allObjects {
		states = r.ObjectManager.GetAllStates()
	} else {
		states = r.ObjectManager.GetDynamicStates()
		r.addCrumbleStates(states)
	}
	state := steppedState{
		objectStates: states,
		roomEffects:  r.effects.Active(r.clock.Now()),
		lava:         r.lavaInfo(),
	}
	if cloaked := r.cloakedStates(); len(cloaked) > 0 {
		state.cloaked = cloaked
	}
	return state
}

// isActivePlayer reports whether playerID is a non-spectator player of the room.
func (r *GameRoom) isActivePlayer(playerID string) bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	player, exists := r.Players[playerID]
	return exists && !player.IsSpectator
}

// addCrumbleStates adds the state of every crumbling platform of the room's map to states. The
// caller must hold simLock.
func (r *GameRoom) addCrumbleStates(states map[string]map[string]interface{}) {
	for _, object := range r.currentMap().GetOrderedObjects() {
		if crumble, ok := object.(*game_objects.CrumbleGameObject); ok {
			states[crumble.GetID()] = crumble.GetState()
		}
	}
}

// isCreatorToken reports whether token is that of the player who created the room, while it is
// in the room.
func (r *GameRoom) isCreatorToken(token string) bool {
	r.LockObject.Lock()
	defer r.LockObject.Unlock()

	player, exists := r.Players[r.creatorID]
	return exists && token != "" && player.Token == token && !player.IsSpectator
}

// currentMap returns the map the room plays on now. It may be called on any goroutine.
func (r *GameRoom) currentMap() game_maps.Map {
	return r.ObjectManager.CurrentMap()
}

// Clock returns the room's sim clock.
func (r *GameRoom) Clock() game_objects.Clock {
	return r.clock
}

// GetRoomDuration returns how long the room has been active since creation.
func (r *GameRoom) GetRoomDuration() time.Duration {
	return time.Since(r.roomCreatedTime)
}

// calculateTickInterval computes the tick interval from TickConfig
func calculateTickInterval(config *TickConfig) (time.Duration, float64, error) {
	if config == nil {
		return DefaultTickInterval, 1.0, nil
	}

	var interval time.Duration
	var multiplier float64

	// TickInterval takes precedence over TickMultiplier
	if config.TickInterval > 0 {
		interval = config.TickInterval
		multiplier = float64(DefaultTickInterval) / float64(interval)
	} else if config.TickMultiplier > 0 {
		multiplier = config.TickMultiplier
		interval = time.Duration(float64(DefaultTickInterval) / multiplier)
	} else {
		return DefaultTickInterval, 1.0, nil
	}

	// Validate bounds
	if interval < MinTickInterval {
		return 0, 0, fmt.Errorf("tick interval %v is below minimum %v", interval, MinTickInterval)
	}
	if interval > MaxTickInterval {
		return 0, 0, fmt.Errorf("tick interval %v exceeds maximum %v", interval, MaxTickInterval)
	}

	return interval, multiplier, nil
}
