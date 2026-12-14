package simclock

// NewWallClockFrom lets tests outside the package make a WallClock on a host whose
// wall clock they can set back.
var NewWallClockFrom = newWallClock
