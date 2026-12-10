package simclock

import (
	"testing"
	"time"
)

func TestManualClockAdvance_Durations_MovesBySum(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		advances []time.Duration
		wantMs   int64
	}{
		{name: "new clock starts at the Unix epoch", advances: nil, wantMs: 0},
		{name: "single advance", advances: []time.Duration{time.Second}, wantMs: 1000},
		{name: "advances accumulate", advances: []time.Duration{20 * time.Millisecond, 20 * time.Millisecond, 960 * time.Millisecond}, wantMs: 1000},
		{name: "negative advance is ignored", advances: []time.Duration{time.Second, -500 * time.Millisecond}, wantMs: 1000},
		{name: "zero advance is a no-op", advances: []time.Duration{0}, wantMs: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			clock := NewManualClock()
			for _, d := range tt.advances {
				clock.Advance(d)
			}
			if got := clock.Now().UnixMilli(); got != tt.wantMs {
				t.Errorf("Now().UnixMilli() = %d, want %d", got, tt.wantMs)
			}
		})
	}
}

func TestManualClockNow_RealTimePasses_Unchanged(t *testing.T) {
	t.Parallel()

	clock := NewManualClock()
	before := clock.Now()
	time.Sleep(20 * time.Millisecond)
	if after := clock.Now(); !after.Equal(before) {
		t.Errorf("manual clock moved without Advance: before %v, after %v", before, after)
	}
}

func TestWallClockNow_RealTimePasses_FollowsRealTime(t *testing.T) {
	t.Parallel()

	clock := NewWallClock()
	before := clock.Now()
	time.Sleep(20 * time.Millisecond)
	if elapsed := clock.Now().Sub(before); elapsed < 20*time.Millisecond {
		t.Errorf("wall clock advanced %v over a 20ms sleep, want at least 20ms", elapsed)
	}
}
