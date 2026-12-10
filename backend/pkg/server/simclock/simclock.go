// Package simclock provides the sim clocks a game room can run on.
//
// A WallClock follows real time; every room that serves live play uses one.
// A ManualClock only moves when it is told to advance, so a room built on it
// advances its simulation by clock time alone, independent of real time.
package simclock

import (
	"sync"
	"time"
)

// WallClock is a sim clock that follows real time.
type WallClock struct{}

// NewWallClock returns a sim clock that follows real time.
func NewWallClock() WallClock {
	return WallClock{}
}

// Now returns the current real time.
func (WallClock) Now() time.Time {
	return time.Now()
}

// ManualClock is a sim clock that only moves when Advance is called.
// It starts at the Unix epoch, so Now().UnixMilli() is the number of
// milliseconds of sim time that have been advanced since it was created.
// It is safe for concurrent use.
type ManualClock struct {
	mu  sync.RWMutex
	now time.Time
}

// NewManualClock returns a manual clock set to the Unix epoch.
func NewManualClock() *ManualClock {
	return &ManualClock{now: time.Unix(0, 0)}
}

// Now returns the clock's current sim time.
func (c *ManualClock) Now() time.Time {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.now
}

// Advance moves the clock forward by d. A sim clock never runs backwards,
// so a negative d is ignored.
func (c *ManualClock) Advance(d time.Duration) {
	if d <= 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}
