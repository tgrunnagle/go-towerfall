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

// WallClock is a sim clock that follows real time. It reads the host's wall clock
// once, when it is made, and from then on advances by the monotonic time that has
// passed. So it never runs backwards when the host's wall clock is set back, and it
// stays apart from that clock by the size of each such step.
type WallClock struct {
	start time.Time
	// since returns the monotonic time that has passed since start
	since func(start time.Time) time.Duration
}

// NewWallClock returns a sim clock that follows real time.
func NewWallClock() WallClock {
	return newWallClock(time.Now, time.Since)
}

func newWallClock(now func() time.Time, since func(time.Time) time.Duration) WallClock {
	return WallClock{start: now(), since: since}
}

// Now returns the time the clock was made plus the real time that has passed since.
func (c WallClock) Now() time.Time {
	return c.start.Add(c.since(c.start))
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
