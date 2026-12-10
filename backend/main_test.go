package main

import (
	"errors"
	"net"
	"net/http"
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
