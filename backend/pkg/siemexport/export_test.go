package siemexport

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"go-ws-server/pkg/server"

	"github.com/google/uuid"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	collogpb "go.opentelemetry.io/proto/slim/otlp/collector/logs/v1"
	"google.golang.org/protobuf/proto"
)

// The tests of this package are not parallel: they capture the process-wide logger.

// logCapture keeps what is logged.
type logCapture struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (c *logCapture) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.buf.Write(p)
}

// lines returns the logged lines that contain text.
func (c *logCapture) lines(text string) []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	var lines []string
	for line := range strings.Lines(c.buf.String()) {
		if strings.Contains(line, text) {
			lines = append(lines, line)
		}
	}
	return lines
}

func captureLog(t *testing.T) *logCapture {
	t.Helper()
	capture := &logCapture{}
	previous := log.Writer()
	log.SetOutput(capture)
	t.Cleanup(func() { log.SetOutput(previous) })
	return capture
}

// waitFor waits until ok returns true.
func waitFor(t *testing.T, what string, timeout time.Duration, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(timeout); !ok(); time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("no %s within %v", what, timeout)
		}
	}
}

// receivedEvent is an event as the SIEM endpoint got it.
type receivedEvent struct {
	name                 string
	attributes, resource map[string]string
}

// receiver is an OTLP/HTTP receiver.
type receiver struct {
	t       *testing.T
	address string

	mu sync.Mutex
	// fail answers a request instead of the receiver, unless it is nil
	fail     http.HandlerFunc
	requests int
	events   []receivedEvent
}

func newReceiver(t *testing.T, fail http.HandlerFunc) *receiver {
	return &receiver{t: t, fail: fail, address: "127.0.0.1:0"}
}

// listen starts the receiver, at its old address if it had one.
func (r *receiver) listen() *http.Server {
	r.t.Helper()
	var listener net.Listener
	waitFor(r.t, "free address for the receiver", 5*time.Second, func() bool {
		var err error
		listener, err = net.Listen("tcp", r.address)
		return err == nil
	})
	r.address = listener.Addr().String()
	httpServer := &http.Server{Handler: r, ReadHeaderTimeout: time.Second}
	go func() { _ = httpServer.Serve(listener) }()
	r.t.Cleanup(func() { _ = httpServer.Close() })
	return httpServer
}

func (r *receiver) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	// Other programs on the machine may look at what listens on its ports
	if req.Method != http.MethodPost || req.URL.Path != "/v1/logs" {
		http.NotFound(w, req)
		return
	}
	body, err := io.ReadAll(req.Body)
	r.mu.Lock()
	r.requests++
	fail := r.fail
	r.mu.Unlock()
	if fail != nil {
		fail(w, req)
		return
	}

	var request collogpb.ExportLogsServiceRequest
	if err != nil || proto.Unmarshal(body, &request) != nil {
		r.t.Errorf("the request is not OTLP protobuf")
	}
	if contentType := req.Header.Get("Content-Type"); contentType != "application/x-protobuf" {
		r.t.Errorf("the content type is %q", contentType)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, resourceLogs := range request.ResourceLogs {
		resource := map[string]string{}
		for _, kv := range resourceLogs.Resource.Attributes {
			resource[kv.Key] = kv.Value.GetStringValue()
		}
		for _, scopeLogs := range resourceLogs.ScopeLogs {
			for _, record := range scopeLogs.LogRecords {
				attributes := map[string]string{}
				for _, kv := range record.Attributes {
					attributes[kv.Key] = kv.Value.GetStringValue()
				}
				r.events = append(r.events, receivedEvent{record.EventName, attributes, resource})
			}
		}
	}
}

func (r *receiver) requestCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.requests
}

// find returns the events with the given name.
func (r *receiver) find(name string) []receivedEvent {
	r.mu.Lock()
	defer r.mu.Unlock()
	var found []receivedEvent
	for _, event := range r.events {
		if event.name == name {
			found = append(found, event)
		}
	}
	return found
}

// backend is the API of a game server with the options for a SIEM endpoint.
type backend struct {
	t   *testing.T
	mux *http.ServeMux
}

func newBackend(t *testing.T, options []server.ServerOption) *backend {
	mux := http.NewServeMux()
	server.NewServer(options...).RegisterRoutes(mux)
	return &backend{t: t, mux: mux}
}

// call sends a request, checks its status, and decodes the response into response.
func (b *backend) call(method, path, token string, body any, status int, response any) {
	b.t.Helper()
	encoded, err := json.Marshal(body)
	if err != nil {
		b.t.Fatal(err)
	}
	req := httptest.NewRequest(method, path, bytes.NewReader(encoded))
	req.Header.Set("X-Player-Token", token)
	rr := httptest.NewRecorder()
	b.mux.ServeHTTP(rr, req)
	if rr.Code != status {
		b.t.Fatalf("%s %s: status %d, want %d: %s", method, path, rr.Code, status, rr.Body.String())
	}
	if response != nil {
		if err := json.Unmarshal(rr.Body.Bytes(), response); err != nil {
			b.t.Fatalf("%s %s: %v", method, path, err)
		}
	}
}

func (b *backend) createGame() server.CreateGameHTTPResponse {
	b.t.Helper()
	var created server.CreateGameHTTPResponse
	b.call("POST", "/api/createGame", "", map[string]any{"playerName": "p", "roomName": "r", "mapType": "default"}, http.StatusOK, &created)
	return created
}

// assertPlays creates a game and checks that its player can walk, which takes ticks.
func (b *backend) assertPlays() {
	b.t.Helper()
	game := b.createGame()
	x := func() any {
		var state server.GetRoomStateResponse
		b.call("GET", "/api/rooms/"+game.RoomID+"/state", game.PlayerToken, nil, http.StatusOK, &state)
		return state.ObjectStates[game.PlayerID]["x"]
	}
	start := x()
	// Away from whichever wall it may stand at
	for _, key := range []string{"D", "A"} {
		b.call("POST", "/api/rooms/"+game.RoomID+"/players/"+game.PlayerID+"/action", game.PlayerToken,
			map[string]any{"actions": []any{map[string]any{"type": "key", "key": key, "isDown": true}}}, http.StatusOK, nil)
		for range 50 {
			if x() != start {
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	b.t.Error("the player does not move, so the room does not tick")
}

func TestSIEMExport_PostsOTLP(t *testing.T) {
	captureLog(t)
	// Neither the endpoint nor the resource of the environment has an effect
	t.Setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://127.0.0.1:1/elsewhere")
	t.Setenv("OTEL_SERVICE_NAME", "another-service")

	instances := map[string]bool{}
	for range 2 {
		r := newReceiver(t, nil)
		r.listen()
		newBackend(t, ServerOptions("http://"+r.address))
		waitFor(t, "towerfall.server.started", 5*time.Second, func() bool { return len(r.find("towerfall.server.started")) == 1 })

		resource := r.find("towerfall.server.started")[0].resource
		if resource["service.name"] != "towerfall-backend" {
			t.Errorf("service.name = %q, want towerfall-backend", resource["service.name"])
		}
		if _, err := uuid.Parse(resource["service.instance.id"]); err != nil {
			t.Errorf("service.instance.id = %q: %v", resource["service.instance.id"], err)
		}
		instances[resource["service.instance.id"]] = true
	}
	if len(instances) != 2 {
		t.Error("two processes would share a service.instance.id")
	}
}

func TestSIEMExport_Endpoint(t *testing.T) {
	tests := []struct {
		endpoint string
		// url is where the logs go, or empty if there is no exporter
		url string
		// off is whether the log says that events are off
		off bool
	}{
		{endpoint: ""},
		{endpoint: "  \t"},
		{endpoint: "http://a b:4318", off: true},
		{endpoint: "http://%zz", off: true},
		{endpoint: "collector:4318", off: true},
		{endpoint: "http://", off: true},
		{endpoint: "http://:4318", off: true},
		{endpoint: "ftp://x:1", off: true},
		{endpoint: "http://hunter2@a b", off: true},
		{endpoint: "http://collector:4318", url: "http://collector:4318/v1/logs"},
		{endpoint: " http://collector:4318/ ", url: "http://collector:4318/v1/logs"},
		{endpoint: "https://collector/otlp", url: "https://collector/otlp/v1/logs"},
	}
	for _, tt := range tests {
		t.Run(tt.endpoint, func(t *testing.T) {
			if tt.url != "" {
				if got, err := logsURL(strings.TrimSpace(tt.endpoint)); err != nil || got != tt.url {
					t.Errorf("logs go to %q (%v), want %q", got, err, tt.url)
				}
				return
			}

			provider, err := newLoggerProvider(tt.endpoint)
			if provider != nil || (err != nil) != tt.off {
				t.Errorf("provider %v with error %v, want none with error: %v", provider, err, tt.off)
			}

			capture := captureLog(t)
			options := ServerOptions(tt.endpoint)
			if len(options) != 0 {
				t.Errorf("%d server options, want none", len(options))
			}
			want := 0
			if tt.off {
				want = 1
			}
			if lines := capture.lines(""); len(lines) != want || len(capture.lines("hunter2")) != 0 {
				t.Errorf("logged %q, want %d lines without the credential", lines, want)
			}
			newBackend(t, options).assertPlays()
		})
	}
}

func TestSIEMExport_EndpointDown_GameGoesOn(t *testing.T) {
	release := make(chan struct{})
	const body = "first line\n2026/01/01 00:00:00 forged line\nlast line"
	tests := []struct {
		name string
		// fail answers the requests during the outage. Without it nothing listens
		fail http.HandlerFunc
		// wait waits until the outage has had its effect
		wait func(r *receiver, capture *logCapture) bool
		// minRequests is how many requests must have failed before the outage ends
		minRequests int
		// release lets the requests that hang go on, if any do
		release func()
		// maxReceived is how many events of the outage may arrive after it
		maxReceived int
	}{
		{
			name: "refuses",
			wait: func(_ *receiver, capture *logCapture) bool { return len(capture.lines("Failed to export")) > 0 },
			// The batch that is being sent may still arrive
			maxReceived: maxQueuedEvents + maxBatchEvents,
		},
		{
			name: "hangs",
			fail: func(w http.ResponseWriter, _ *http.Request) {
				<-release
				w.WriteHeader(http.StatusInternalServerError)
			},
			wait:        func(r *receiver, _ *logCapture) bool { return r.requestCount() > 0 },
			release:     func() { close(release) },
			maxReceived: maxQueuedEvents,
		},
		{
			name: "answers 500",
			fail: func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = io.WriteString(w, body)
			},
			wait:        func(_ *receiver, capture *logCapture) bool { return len(capture.lines("Failed to export")) > 0 },
			minRequests: 3, // So that there are failures to leave out of the log
			maxReceived: maxQueuedEvents,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			capture := captureLog(t)
			r := newReceiver(t, tt.fail)
			httpServer := r.listen()
			if tt.fail == nil {
				_ = httpServer.Close()
			}
			b := newBackend(t, ServerOptions("http://"+r.address))
			waitFor(t, "failed export", 15*time.Second, func() bool { return tt.wait(r, capture) })

			// More events than may wait, with no delay for the requests that cause them
			start := time.Now()
			for range 2 * maxQueuedEvents {
				b.call("POST", "/api/joinGame", "", map[string]any{"playerName": "p", "roomCode": "none", "roomPassword": "x"}, http.StatusNotFound, nil)
			}
			if elapsed := time.Since(start); elapsed > 5*time.Second {
				t.Errorf("%d requests took %v", 2*maxQueuedEvents, elapsed)
			}
			b.assertPlays()
			waitFor(t, "further failed exports", 5*time.Second, func() bool { return r.requestCount() >= tt.minRequests })

			r.mu.Lock()
			r.fail = nil
			r.mu.Unlock()
			if tt.fail == nil {
				r.listen()
			}
			if tt.release != nil {
				tt.release()
			}

			game := b.createGame()
			waitFor(t, "event of a game created after the outage", 15*time.Second, func() bool {
				for _, event := range r.find("towerfall.room.created") {
					if event.attributes["room.id"] == game.RoomID {
						return true
					}
				}
				return false
			})
			if got := len(r.find("towerfall.access.denied")); got > tt.maxReceived {
				t.Errorf("%d events of the outage arrived, want at most %d", got, tt.maxReceived)
			}

			if lines := capture.lines("Failed to export"); len(lines) > 1 {
				t.Errorf("logged %d failures, want at most one: %q", len(lines), lines)
			}
			for _, line := range capture.lines("forged line") {
				if !strings.Contains(line, "Failed to export") {
					t.Errorf("the response forged the log line %q", line)
				}
			}
		})
	}
}

// failingExporter fails every export with err.
type failingExporter struct {
	sdklog.Exporter
	err error
}

func (e failingExporter) Export(context.Context, []sdklog.Record) error { return e.err }

func TestSIEMExport_FailureLog_OneShortLinePerMinute(t *testing.T) {
	capture := captureLog(t)
	synctest.Test(t, func(t *testing.T) {
		exporter := &failureLogger{Exporter: failingExporter{err: errors.New("bad\nanswer " + strings.Repeat("x", 10_000))}}
		for range 121 {
			if err := exporter.Export(t.Context(), nil); err != nil {
				t.Errorf("Export returned %v", err)
			}
			time.Sleep(time.Second)
		}
	})
	lines := capture.lines("")
	if len(lines) != 3 {
		t.Fatalf("logged %d lines in 121 s, want 3", len(lines))
	}
	if !strings.Contains(lines[0], `bad\nanswer`) || len(lines[0]) > 500 {
		t.Errorf("logged %q, want an escaped and shortened error", lines[0])
	}
}
