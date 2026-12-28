package server

import (
	"bytes"
	"context"
	"net"
	"runtime/pprof"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"go-ws-server/pkg/server/types"
)

// writersWaiting counts the goroutines that write to a connection of a room, or wait to, among
// those with a profiler label "test" of the given value.
func writersWaiting(t *testing.T, label string) int {
	t.Helper()
	var profile bytes.Buffer
	if err := pprof.Lookup("goroutine").WriteTo(&profile, 1); err != nil {
		t.Fatal(err)
	}
	total := 0
	// Each record starts with the number of goroutines that share its stack and labels
	for record := range strings.SplitSeq(profile.String(), "\n\n") {
		if !strings.Contains(record, strconv.Quote(label)) || !strings.Contains(record, "writeToRoomConnection") {
			continue
		}
		count, _, _ := strings.Cut(record, " @ ")
		// The first record comes after a heading
		n, err := strconv.Atoi(count[strings.LastIndexByte(count, '\n')+1:])
		if err != nil {
			t.Fatalf("goroutine profile record %q: %v", record, err)
		}
		total += n
	}
	return total
}

// AC1.5 of #497: a client that stops reading loses its connection about 10 s after the first write
// that blocks, and holds up neither the other clients nor, from then on, any goroutine.
func TestWriteDeadline_StalledClient_Disconnected(t *testing.T) {
	if testing.Short() {
		t.Skip("waits for the deadline of a write, 10 s")
	}
	t.Parallel()
	// Every goroutine that the server starts inherits the label
	var st *siemTest
	pprof.Do(context.Background(), pprof.Labels("test", t.Name()), func(context.Context) { st = newSIEMTest(t) })
	created, room := st.create(freePlayRequest)
	stalled := st.connect(room, created.PlayerID, created.PlayerToken)
	joined := joinRoom(t, st.server, created, "reader", false)
	reader := st.connect(room, joined.PlayerID, joined.PlayerToken)
	if err := stalled.ws.NetConn().(*net.TCPConn).SetReadBuffer(4096); err != nil {
		t.Fatal(err)
	}

	st.server.serverLock.Lock()
	var stalledConn *Connection
	for _, conn := range st.server.connectionsByRoom[room.ID] {
		if conn.PlayerID == created.PlayerID {
			stalledConn = conn
		}
	}
	st.server.serverLock.Unlock()
	isConnected := func() bool {
		st.server.serverLock.Lock()
		defer st.server.serverLock.Unlock()
		_, connected := st.server.connectionsByRoom[room.ID][stalledConn.ID]
		return connected
	}

	// The reader gets updates all the time, and its longest wait for one is recorded. It reads until
	// the test closes its connection: if it stopped, the writes to it would block too
	var received, longestWait atomic.Int64
	go func() {
		last := time.Now()
		for {
			var msg types.Message
			if err := reader.ws.ReadJSON(&msg); err != nil {
				return
			}
			longestWait.Store(max(longestWait.Load(), int64(time.Since(last))))
			last = time.Now()
			received.Add(1)
		}
	}()

	// Updates fill the buffers to the client that does not read, until a write blocks and keeps
	// WriteMutex. lastFree is the last time that nothing was being written, up to that block: the
	// mutex is free again once the connection is closed, a moment before the server forgets it
	padding := strings.Repeat("x", 64<<10)
	lastFree := time.Now()
	waiting := 0
	for start := time.Now(); isConnected(); time.Sleep(20 * time.Millisecond) {
		if time.Since(start) > time.Minute {
			t.Fatal("the client that does not read is still connected after a minute")
		}
		if waiting == 0 && stalledConn.WriteMutex.TryLock() {
			stalledConn.WriteMutex.Unlock()
			lastFree = time.Now()
		}
		if time.Since(lastFree) > WEBSOCKET_WRITE_TIMEOUT/2 && waiting == 0 {
			waiting = writersWaiting(t, t.Name())
		}
		st.server.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: room.ID, Update: &types.GameUpdate{Seq: 1, MapTheme: padding}}
	}
	blocked := time.Since(lastFree)
	if blocked < WEBSOCKET_WRITE_TIMEOUT-time.Second || blocked > WEBSOCKET_WRITE_TIMEOUT+3*time.Second {
		t.Errorf("the connection was lost %v after the first write that blocked, want about %v", blocked, WEBSOCKET_WRITE_TIMEOUT)
	}
	if waiting < 2 {
		t.Errorf("%d goroutines wrote or waited to write while a write blocked, want several", waiting)
	}

	// The wait for one more update counts too
	before := received.Load()
	st.server.queueFullUpdate(room.ID)
	waitUntil(t, "the other client gets another update", func() bool { return received.Load() > before })
	if longest := time.Duration(longestWait.Load()); longest > 2*time.Second {
		t.Errorf("the other client waited up to %v for an update, want it to get them all the time", longest)
	}
	waitUntil(t, "no goroutine writes or waits to write", func() bool { return writersWaiting(t, t.Name()) == 0 })
}
