//go:build !race

package server

// raceEnabled reports whether the tests run under the race detector, which slows
// the simulation several times over.
const raceEnabled = false
