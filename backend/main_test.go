package main

import (
	"bytes"
	"context"
	"errors"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"go-ws-server/pkg/server"
)

// startTestServer serves h through newHTTPServer on a loopback listener and returns its address.
func startTestServer(t *testing.T, h http.Handler) (*http.Server, string) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	srv := newHTTPServer(ln.Addr().String(), h)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			t.Errorf("serve: %v", err)
		}
	}()
	t.Cleanup(func() {
		_ = srv.Close()
	})
	return srv, ln.Addr().String()
}

func TestNewHTTPServer_ReadHeaderTimeout(t *testing.T) {
	t.Parallel()

	srv, addr := startTestServer(t, http.NotFoundHandler())
	if srv.ReadHeaderTimeout != 10*time.Second {
		t.Fatalf("ReadHeaderTimeout = %v, want %v", srv.ReadHeaderTimeout, 10*time.Second)
	}
	if srv.Addr != addr {
		t.Errorf("Addr = %q, want %q", srv.Addr, addr)
	}
	if testing.Short() {
		t.Skip("waits out the 10s header timeout on a live connection")
	}

	conn, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer func() { _ = conn.Close() }()

	// Send a request line and one header, but never the blank line that ends the headers.
	start := time.Now()
	if _, err := conn.Write([]byte("GET / HTTP/1.1\r\nHost: example\r\n")); err != nil {
		t.Fatalf("write partial request: %v", err)
	}

	// The server should close the connection once ReadHeaderTimeout passes. The read
	// deadline only guards the test against hanging if it does not.
	if err := conn.SetReadDeadline(time.Now().Add(srv.ReadHeaderTimeout + 5*time.Second)); err != nil {
		t.Fatalf("set read deadline: %v", err)
	}
	buf := make([]byte, 1024)
	n, err := conn.Read(buf)
	elapsed := time.Since(start)

	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		t.Fatalf("connection still open %v after a partial request; want it closed after %v", elapsed, srv.ReadHeaderTimeout)
	}
	if err == nil {
		t.Fatalf("read %q from a partial request; want the connection closed", buf[:n])
	}
	if elapsed < srv.ReadHeaderTimeout-time.Second {
		t.Errorf("connection closed after %v; want it held for ReadHeaderTimeout %v", elapsed, srv.ReadHeaderTimeout)
	}
}

func TestNewHTTPServer_IdleWebSocketSurvivesHeaderTimeout(t *testing.T) {
	if testing.Short() {
		t.Skip("idles past the 10s header timeout")
	}
	t.Parallel()

	mux := http.NewServeMux()
	mux.HandleFunc("/ws", server.NewServer().HandleWebSocket)
	srv, addr := startTestServer(t, mux)

	ws, resp, err := websocket.DefaultDialer.Dial("ws://"+addr+"/ws", nil)
	if err != nil {
		t.Fatalf("dial /ws: %v", err)
	}
	_ = resp.Body.Close()
	defer func() { _ = ws.Close() }()

	time.Sleep(srv.ReadHeaderTimeout + time.Second)

	// A ping the server answers with a pong shows both directions of the connection still work.
	const payload = "still-open"
	pong := make(chan string, 1)
	ws.SetPongHandler(func(appData string) error {
		pong <- appData
		return nil
	})
	readErr := make(chan error, 1)
	go func() {
		for {
			if _, _, err := ws.ReadMessage(); err != nil {
				readErr <- err
				return
			}
		}
	}()

	if err := ws.WriteControl(websocket.PingMessage, []byte(payload), time.Now().Add(5*time.Second)); err != nil {
		t.Fatalf("write ping after idling: %v", err)
	}
	select {
	case got := <-pong:
		if got != payload {
			t.Errorf("pong payload = %q, want %q", got, payload)
		}
	case err := <-readErr:
		t.Fatalf("connection failed after idling: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("no pong within 5s after idling")
	}
}

func TestRateLimit_Setting(t *testing.T) {
	// Stepped rooms have no tick loop, so the rooms that this leaves behind do nothing
	const create = `{"playerName": "p", "roomName": "r", "mapType": "default", "trainingMode": true, "stepped": true}`
	newTestServer := func(hops string, isSet bool) (*server.Server, error) {
		return newServer(func(name string) string {
			if name == server.TrainingStepAPIEnvVar {
				return "true"
			}
			if name == server.RateLimitProxyHopsEnvVar && isSet {
				return hops
			}
			return ""
		})
	}

	valid := []struct {
		name, hops string
		isSet      bool
		// created is how many of 100 creates in a row succeed
		created int
		log     string
	}{
		{"unset", "", false, 100, "Client limits are off"},
		{"empty", "", true, 100, "Client limits are off"},
		{"no proxies", "0", true, 10, "Client limits are on (RATE_LIMIT_PROXY_HOPS=0)"},
		{"most proxies", "5", true, 10, "Client limits are on (RATE_LIMIT_PROXY_HOPS=5)"},
	}
	for _, tt := range valid {
		t.Run(tt.name, func(t *testing.T) {
			var logged bytes.Buffer
			log.SetOutput(&logged)
			srv, err := newTestServer(tt.hops, tt.isSet)
			log.SetOutput(os.Stderr)
			if err != nil {
				t.Fatalf("newServer: %v", err)
			}
			if !strings.Contains(logged.String(), tt.log) {
				t.Errorf("the log has %q, want %q in it", logged.String(), tt.log)
			}

			created := 0
			for range 100 {
				rr := httptest.NewRecorder()
				srv.HandleCreateGame(rr, httptest.NewRequest(http.MethodPost, "/api/createGame", strings.NewReader(create)))
				if rr.Code == http.StatusOK {
					created++
				}
			}
			if created != tt.created {
				t.Errorf("%d of 100 creates succeeded, want %d", created, tt.created)
			}
		})
	}

	for _, hops := range []string{"-1", "6", "two", "10", "1.0", "+1", "01", " 1", " "} {
		t.Run("invalid "+strconv.Quote(hops), func(t *testing.T) {
			srv, err := newTestServer(hops, true)
			if srv != nil || err == nil || !strings.Contains(err.Error(), "RATE_LIMIT_PROXY_HOPS") {
				t.Errorf("server %v, error %v, want no server and an error that names RATE_LIMIT_PROXY_HOPS", srv, err)
			}
		})
	}
}

// resolved counts the attempts of this package's tests to reach a DNS server.
var resolved atomic.Int32

func init() {
	// Replaced for the whole process and not restored: a directory round started by a test
	// may still be resolving after the test ends
	net.DefaultResolver = &net.Resolver{PreferGo: true, Dial: func(context.Context, string, string) (net.Conn, error) {
		resolved.Add(1)
		return nil, errors.New("no DNS in the tests")
	}}
}

// The room directory is on only with peers. Not parallel: it counts what the process resolves.
func TestNewHTTPServers_Peers(t *testing.T) {
	const directoryPath = "/internal/roomDirectory"
	tests := []struct {
		name  string
		peers string
		addrs []string
	}{
		{"without peers", "", []string{":4000"}},
		{"with peers", "peers.invalid.", []string{":4000", ":4002"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv, err := newServer(func(name string) string {
				if name == server.PeersHostEnvVar {
					return tt.peers
				}
				return ""
			})
			if err != nil {
				t.Fatal(err)
			}

			var addrs []string
			for _, httpServer := range newHTTPServers(srv) {
				addrs = append(addrs, httpServer.Addr)
				if httpServer.ReadHeaderTimeout != readHeaderTimeout {
					t.Errorf("the server on %s has the header timeout %v, want %v", httpServer.Addr, httpServer.ReadHeaderTimeout, readHeaderTimeout)
				}
				// Clients reach port 4000, and only the peers port 4002
				for path, wantOn := range map[string]string{"/health": ":4000", directoryPath: ":4002"} {
					recorder := httptest.NewRecorder()
					httpServer.Handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, path, nil))
					if served := recorder.Code == http.StatusOK; served != (httpServer.Addr == wantOn) {
						t.Errorf("%s on %s got %d", path, httpServer.Addr, recorder.Code)
					}
				}
			}
			if !slices.Equal(addrs, tt.addrs) {
				t.Errorf("the servers listen on %q, want %q", addrs, tt.addrs)
			}

			before := resolved.Load()
			srv.StartDirectoryRounds(t.Context())
			if tt.peers == "" {
				time.Sleep(200 * time.Millisecond) // a first round would start at once
				if n := resolved.Load() - before; n != 0 {
					t.Errorf("the server resolved %d times, want never", n)
				}
				return
			}
			for deadline := time.Now().Add(5 * time.Second); resolved.Load() == before; time.Sleep(time.Millisecond) {
				if time.Now().After(deadline) {
					t.Fatal("no round resolved the peers")
				}
			}
		})
	}
}
