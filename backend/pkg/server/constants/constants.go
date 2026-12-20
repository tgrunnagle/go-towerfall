package constants

import "math"

// Physics constants
const (
	AccelerationDueToGravityMetersPerSec2 = 20.0 // for arrows; players have PlayerGravityMetersPerSec2
	MaxVelocityMetersPerSec               = 30.0 // on each axis; arrows have ArrowMaxVelocityMetersPerSec
	PxPerMeter                            = 20.0
	CollisionAngleThreshold               = math.Pi * 0.2
)

// Room constants
const (
	RoomSizeMetersX        = 40.0
	RoomSizeMetersY        = 40.0
	RoomSizePixelsX        = RoomSizeMetersX * PxPerMeter
	RoomSizePixelsY        = RoomSizeMetersY * PxPerMeter
	RoomWrapDistanceMeters = 2.0
	RoomWrapDistancePx     = RoomWrapDistanceMeters * PxPerMeter
)

// Object types
const (
	ObjectTypePlayer = "player"
	ObjectTypeBullet = "bullet"
	ObjectTypeBlock  = "block"
	ObjectTypeArrow  = "arrow"
	ObjectTypeItem   = "item"
	// The cells of a map that do something to a player who touches them. Neither is solid
	ObjectTypeJumpPad = "jump_pad" // throws a player up
	ObjectTypeSpikes  = "spikes"   // kills a player
	// A run of cells of a map in one row that is solid until a player has rested on it for a
	// while, then goes, and comes back
	ObjectTypeCrumble = "crumble"
)

// Item kinds. game_objects.ItemKinds lists those that can drop
const (
	ItemKindBomb   = "bomb"   // turns the next arrow its holder fires into a bomb arrow
	ItemKindShield = "shield" // saves its holder from one death
	ItemKindSwap   = "swap"   // turns the next arrow its holder fires into a swap arrow
	ItemKindBouncy = "bouncy" // turns the next arrow its holder fires into a bouncy arrow
	ItemKindMine   = "mine"   // turns the next arrow its holder fires into a mine where it lands
	ItemKindSplit  = "split"  // makes the next shot of its holder fire three arrows
	ItemKindGhost  = "ghost"  // turns the next arrow its holder fires into a ghost arrow
	ItemKindBlink  = "blink"  // turns the next arrow its holder fires into a blink arrow

	ItemKindBlackHole = "blackhole" // turns the next arrow its holder fires into a black hole where it lands

	ItemKindRecall = "recall" // makes the next arrow its holder fires fly back to its shooter after it landed

	ItemKindFeatherBoots = "boots"      // gives its holder one more air move and a slower fall for a while
	ItemKindMagnet       = "magnet"     // pulls the arrows on the ground to its holder for a while
	ItemKindCloak        = "cloak"      // hides its holder from the other players for a while
	ItemKindGiant        = "giant"      // makes its holder twice as big for a while
	ItemKindHotPotato    = "hotpotato"  // kills its holder after a while, unless it passes it on by touching another player
	ItemKindLowGravity   = "lowgravity" // lowers the gravity of every player and arrow in the room for a while
)

// Object state keys
// Note these are sent to the client, so short names are preferred
const (
	StateID                 = "id"
	StateName               = "name"
	StateX                  = "x"
	StateY                  = "y"
	StateWidth              = "w"
	StateHeight             = "h"
	StateDx                 = "dx"
	StateDy                 = "dy"
	StateLastLocUpdateTime  = "llut"
	StateDir                = "dir"  // direction in radians, 0 is right
	StateRadius             = "rad"  // radius of the object bounding circle
	StatePoints             = "pts"  // array of points for polygon objects
	StateHealth             = "h"    // health of the object
	StateDestroyed          = "d"    // destroyed state (boolean)
	StateDestroyedAtX       = "dAtX" // x position when destroyed
	StateDestroyedAtY       = "dAtY" // y position when destroyed
	StateDead               = "dead" // dead state (boolean)
	StateArrowGrounded      = "ag"   // arrow grounded state (boolean)
	StateShooting           = "sht"  // shooting state (boolean)
	StateShootingStartTime  = "shts" // shooting start time (float64)
	StateJumpCount          = "jc"   // air moves used, jumps and dashes; touching ground or a stomp resets it to 0 and a wall jump sets it to 1 (int)
	StateArrowCount         = "ac"   // arrow count (int)
	StateArrowOwner         = "own"  // arrow owner player ID (string)
	StateDashing            = "dsh"  // dashing state (boolean), worked out when the state is read
	StateDashCooldownUntil  = "dcd"  // sim time in ms, same unit as shcd, at which the current or last dash cooldown ends (float64)
	StateCatching           = "cth"  // whether the catch window is open (boolean), worked out when the state is read
	StateCatchCooldownUntil = "ccd"  // sim time in ms, same unit as shcd, at which the current or last catch cooldown ends (float64)
	StateItem               = "itm"  // kind of the item the player holds, or "" (string)
	StateEffects            = "fx"   // the player items that act on the player: kind -> sim time in ms, same unit as shcd, at which it ends, or 0 without an end (map[string]float64)
	StateCloaked            = "clk"  // whether this is what the other players get of a cloaked player, with the place of its last shimmer; false in the true state, which the player itself and spectators get (boolean)
	StateKind               = "kind" // what an item is; of an arrow, the arrow item whose power it has, until that is used up, otherwise "" (string)
	StateBounces            = "bnc"  // how often a bouncy arrow has bounced; other arrows have none (int)
	StateArmed              = "arm"  // of an arrow, whether it is a mine that a player sets off by coming near (boolean)
	StateReach              = "rch"  // of an arrow, the reach in px of the black hole it is, while that is open, otherwise 0 (float64)
	StateShotCooldownUntil  = "shcd" // sim time in ms, same unit as shts, at which the current or last shot cooldown ends (float64)
	StateTeam               = "team" // of a player in a match room or a stepped room with teams, its team, 1 or 2; players of other rooms have none (int)
)

// State keys of a crumbling platform, besides its pts
const (
	StateGone   = "gone"   // whether it has gone and is not solid (boolean)
	StateGoesMs = "goesMs" // sim time in ms, same unit as shcd, at which it goes, or 0 while nobody has set it off (int64)
)

// Player constants
const (
	PlayerRadius                   = 20.0
	PlayerSpeedXMetersPerSec       = 15.0
	PlayerJumpSpeedMetersPerSec    = 26.5
	PlayerGravityMetersPerSec2     = 35.0
	PlayerDashSpeedMetersPerSec    = 30.0
	PlayerDashDurationSec          = 0.15
	PlayerDashCooldownSec          = 0.5  // from the start of the dash
	PlayerWallJumpReachPx          = 4.0  // the widest gap between a player's side and a wall it can kick off
	PlayerWallJumpLockSec          = 0.2  // after a wall jump, A and D do not steer for this long
	PlayerCatchWindowSec           = 0.15 // from the right click
	PlayerCatchCooldownSec         = 0.75 // from the right click, after a window without a catch
	PlayerStartingHealth           = 100
	PlayerMaxJumps                 = 2    // air moves without feather boots, a jump or a dash each, before the player must land, on the ground or on another player, or kick off a wall
	PlayerStompMinHeightPx         = 28.0 // how far above the victim a stomper is at first contact, within about 45 degrees of straight up
	PlayerStompMinFallMetersPerSec = 5.0  // the slowest fall that stomps
	PlayerStompBounceMetersPerSec  = 20.0 // up, after a stomp
	PlayerRespawnTimeSec           = 5.0
	PlayerShieldGraceSec           = 0.5 // after its shield popped, a player cannot die for this long
	PlayerMassKg                   = 50.0
	PlayerStartingArrows           = 4 // also after each respawn
	PlayerMaxArrows                = 4
	SpawnOccupiedDistancePx        = 100.0 // a living player this close to a spawn location occupies it
)

// Bullet constants
const (
	BulletDistance    = 1024.0 // Distance in pixels
	BulletLifetimeSec = 0.1
)

// Arrow constants
const (
	ArrowMinLaunchSpeedMetersPerSec = 15.0 // of a shot released at the press time
	ArrowMaxLaunchSpeedMetersPerSec = 40.0 // of a shot at full charge
	ArrowMaxPowerTimeSec            = 0.8  // the time to full charge
	ArrowOverchargeBreakSec         = 1.0  // a shot held this long past full charge breaks
	ArrowBreakCooldownSec           = 1.0  // after a break, a new shot cannot start for this long
	ArrowShotCooldownSec            = 0.5  // after a release that fires, likewise; keep under 0.98 s for the game client's isShotBreak()
	ArrowMassKg                     = 0.1
	ArrowMaxVelocityMetersPerSec    = ArrowMaxLaunchSpeedMetersPerSec // on each axis; a lower cap would turn the fastest shots off their aim
	ArrowLengthMeters               = 1.0
	ArrowLengthPx                   = ArrowLengthMeters * PxPerMeter
	ArrowDestroyDistanceMeters      = 5.0
	ArrowDestroyDistancePx          = ArrowDestroyDistanceMeters * PxPerMeter
	ArrowGroundedRadiusMeters       = 0.5
	ArrowGroundedRadiusPx           = ArrowGroundedRadiusMeters * PxPerMeter
	ArrowLandedLifetimeSec          = 15.0 // how long a landed arrow lies before it vanishes; a mine lies for MineLifetimeSec first
)

// Item constants
const (
	ItemRadius            = 12.0
	ItemDropIntervalSec   = 10.0 // from the start of the room, or from when the last item was taken, unless the room sets its own
	BombBlastRadiusPx     = 80.0 // from the centre of a blast, of a bomb, a mine or a hot potato, to the centre of a player it kills
	BouncyArrowBounces    = 3    // contacts with a block that a bouncy arrow bounces off; the next one lands it
	BouncyArrowSpeedRatio = 0.9  // the part of its speed that a bouncy arrow keeps at each bounce
	GhostArrowDurationSec = 2.0  // after the shot, a ghost arrow passes through blocks for this long
	MineArmTimeSec        = 1.0  // from the landing, before a mine reacts to players
	MineTriggerRadiusPx   = 50.0 // from an armed mine to the centre of a player that sets it off
	MineLifetimeSec       = 30.0 // from the landing, until a mine that nobody set off is an ordinary arrow

	BlinkArrowStepPx = 1.0 // how far apart the places are that are tried for a blink arrow's shooter, back along its way

	SplitArrowAngleDeg         = 12.0 // from the middle arrow of a split shot to each of the other two
	SplitArrowExtraLifetimeSec = 10.0 // how long those two lie before they vanish

	BlackHoleLifetimeSec        = 2.0    // from when a black hole opens until it closes
	BlackHoleReachPx            = 200.0  // from the centre of a black hole to the centre of a player or the point of an arrow it pulls
	BlackHolePullPxPerSec2      = 7200.0 // the acceleration of a player at the centre of a black hole; it falls evenly to 0 at the edge of its reach
	BlackHolePullDragPerSec     = 6.0    // the part of its pull velocity a player loses per second, so that the pull settles at a speed that falls towards the edge
	BlackHoleMaxPullPxPerSec    = 600.0  // the fastest a black hole moves a player, as fast as a dash
	BlackHoleArrowSpeedPxPerSec = 300.0  // of a landed arrow sliding towards a black hole

	RecallArrowDelaySec          = 0.5  // from its landing until a recall arrow flies back
	RecallArrowSpeedMetersPerSec = 25.0 // on its way back
	RecallArrowReturnSec         = 3.0  // how long it flies back at most, before it is an ordinary arrow

	FeatherBootsDurationSec      = 8.0 // from when feather boots are taken
	FeatherBootsAirMoves         = 3   // the air moves of a player with feather boots, instead of PlayerMaxJumps
	FeatherBootsFallGravityRatio = 0.6 // the part of its gravity that acts on a player with feather boots while it moves down

	MagnetDurationSec            = 5.0  // from when a magnet is taken
	MagnetArrowSpeedMetersPerSec = 15.0 // of an arrow on its way to the holder of a magnet

	CloakDurationSec        = 6.0 // from when a cloak is taken; firing an arrow ends it
	CloakShimmerIntervalSec = 1.0 // from one time the other players see where a cloaked player is to the next; the first is when it takes the cloak

	GiantDurationSec              = 8.0              // from when the item is taken
	GiantRadiusPx                 = 2 * PlayerRadius // of a player that it makes a giant
	GiantShakeMinFallMetersPerSec = 10.0             // the slowest fall after which a giant's landing on the ground shakes it
	GiantShakeReachPx             = 160.0            // from the centre of a giant that lands to the centre of a player it throws up
	GiantThrowSpeedMetersPerSec   = 12.0             // up, of a player that is thrown

	HotPotatoFuseSec        = 6.0 // from when a hot potato is taken until it explodes, however often it is passed on
	HotPotatoReturnDelaySec = 0.5 // after passing on a hot potato, a player cannot be given one for this long

	LowGravityDurationSec = 8.0 // from when it is taken; taking another starts it again
	LowGravityRatio       = 0.4 // the part of their normal gravity that acts on players and arrows meanwhile
)

// Block constants
const (
	BlockSizeUnitMeters float64 = 1.0
	BlockSizeUnitPixels float64 = BlockSizeUnitMeters * PxPerMeter
)

// Jump pad and spikes constants
const (
	JumpPadSpeedMetersPerSec = MaxVelocityMetersPerSec // up, of a player that a jump pad throws
	SpikesInsetPx            = 4.0                     // the part of each side of a spikes cell that does not kill
)

// Crumbling platform constants
const (
	CrumbleGoSec    = 0.5 // from when a living player first rests on a crumbling platform until it goes
	CrumbleBackSec  = 5.0 // from when a crumbling platform goes until it comes back, once no living player is in its place
	CrumbleMinCells = 4   // the fewest cells of a crumbling platform: a player never falls through a gap of 1 cell, and only from the middle of one of 2
)
