package game_objects

import "time"

// Clock is the sim clock: the per-room source of "now" for the simulation.
// Every game object in a room reads the same Clock, so the simulation advances
// by clock time alone. Implementations live in the simclock package.
type Clock interface {
	Now() time.Time
}
