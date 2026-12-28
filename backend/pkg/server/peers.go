package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"time"
)

// PeersHostEnvVar is the environment variable with the host that main passes to WithPeers.
const PeersHostEnvVar = "BACKEND_PEERS_HOST"

const (
	// forwardedHeader marks a request that a peer passed on. Anyone can send it, so it proves
	// nothing about the sender.
	forwardedHeader = "X-Towerfall-Forwarded"

	// peerRoomsPath is where a peer says whether it holds a room.
	peerRoomsPath = "/internal/rooms"

	// findOwnerTimeout bounds resolving and asking the peers together.
	findOwnerTimeout = 2 * time.Second
	// knownOwnerTimeout bounds asking the owner that the room directory names, before all peers
	// are asked.
	knownOwnerTimeout = time.Second
	// peerConnectTimeout bounds connecting to a peer.
	peerConnectTimeout = time.Second
	// ownerAnswerTimeout bounds the wait for the owner to start its answer. Adding a bot may
	// take it as long as botServiceClient waits.
	ownerAnswerTimeout = 12 * time.Second

	// maxPassedOnBodyBytes caps the body of a passed-on request, as HandleBotAction caps its own.
	maxPassedOnBodyBytes = 1 << 20

	// gameServerUnavailableMessage is the error in the response to a request whose room may
	// exist on a peer that cannot be reached.
	gameServerUnavailableMessage = "Game server unavailable"
)

// roomKey is what a request names its room by. It is also the name of the query parameter
// that asks a peer for the room.
type roomKey string

const (
	roomKeyCode roomKey = "code"
	roomKeyID   roomKey = "id"
)

// peers finds the owner of a room: the server of the same deployment whose memory holds it.
type peers struct {
	// resolve returns the host:port of every peer, this server included
	resolve func(ctx context.Context) ([]string, error)
	// directoryAddress returns where the peer that resolve returned as address serves its room
	// directory
	directoryAddress func(address string) string
	// shuffle puts the peers into the order in which a round tries them
	shuffle func(addresses []string)
	// transport carries the lookups, the rounds and the passed-on requests
	transport http.RoundTripper
	// roundInterval is the time from the end of a round to the start of the next
	roundInterval time.Duration

	// directory is what this server knows about which peer owns which rooms
	directory *roomDirectory
	// failedRounds counts the rounds that failed in a row. Only runDirectoryRound uses it
	failedRounds int
}

// WithPeers makes the server pass on requests for rooms it does not hold to the peer that
// does. The peers are the addresses that host resolves to, each serving on port, and its room
// directory on RoomDirectoryPort. With an empty host, as without this option, the server
// never looks beyond itself.
func WithPeers(host, port string) ServerOption {
	return func(s *Server) {
		if host == "" {
			return
		}
		s.peers = &peers{
			resolve: func(ctx context.Context) ([]string, error) {
				return resolveHost(ctx, host, port)
			},
			directoryAddress: func(address string) string {
				ip, _, _ := net.SplitHostPort(address) // address comes from net.JoinHostPort
				return net.JoinHostPort(ip, RoomDirectoryPort)
			},
			shuffle: func(addresses []string) {
				rand.Shuffle(len(addresses), func(i, j int) { //nolint:gosec // G404: choosing a peer is no security decision
					addresses[i], addresses[j] = addresses[j], addresses[i]
				})
			},
			directory:     newRoomDirectory(),
			roundInterval: directoryRoundInterval,
			transport: &http.Transport{
				DialContext:           (&net.Dialer{Timeout: peerConnectTimeout}).DialContext,
				ResponseHeaderTimeout: ownerAnswerTimeout,
				// A Transport sends a request again when a kept-alive connection turns out to
				// be closed, but a join that got lost on the way back has added its player. So
				// no connection is kept. DisableKeepAlives would do that too, but tell the peer
				// to close the connection, and then net/http does not read the rest of a body
				// that a handler left, which can reset the connection and lose the answer
				MaxIdleConnsPerHost: -1,
				DisableCompression:  true,
			},
		}
	}
}

func resolveHost(ctx context.Context, host, port string) ([]string, error) {
	ips, err := net.DefaultResolver.LookupHost(ctx, host)
	if err != nil {
		return nil, err
	}
	addresses := make([]string, 0, len(ips))
	for _, ip := range ips {
		addresses = append(addresses, net.JoinHostPort(ip, port))
	}
	return addresses, nil
}

// resolvePeers returns the addresses of all peers, and drops the others from the directory.
func (p *peers) resolvePeers(ctx context.Context) ([]string, error) {
	addresses, err := p.resolve(ctx)
	if err != nil {
		return nil, fmt.Errorf("resolve the peers: %w", err)
	}
	if len(addresses) == 0 {
		return nil, errors.New("resolve the peers: no address")
	}
	p.directory.keepOnly(addresses)
	return addresses, nil
}

// findKnownOwner asks the peer that the room directory names as the owner of the room, if it
// names one, whether it still holds the room. It returns the peer's address if it does, and ""
// if all peers have to be asked.
func (p *peers) findKnownOwner(ctx context.Context, key roomKey, value string) string {
	address, roomID, found := p.directory.find(key, value)
	if !found {
		return ""
	}
	ctx, cancel := context.WithTimeout(ctx, knownOwnerTimeout)
	defer cancel()
	holds, err := p.holdsRoom(ctx, address, key, value)
	if err != nil {
		return ""
	}
	if !holds {
		p.directory.forget(address, roomID)
		return ""
	}
	return address
}

// findOwner asks all peers at once for the room that key names as value. It returns the
// address of the first that holds it, or "" if every peer answered that it does not. It
// returns an error if none holds it and one could not be asked.
func (p *peers) findOwner(ctx context.Context, key roomKey, value string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, findOwnerTimeout)
	defer cancel()

	addresses, err := p.resolvePeers(ctx)
	if err != nil {
		return "", err
	}

	type answer struct {
		address string
		holds   bool
		err     error
	}
	// Buffered, so that the answers after the first owner's hold up nobody
	answers := make(chan answer, len(addresses))
	for _, address := range addresses {
		go func() {
			holds, err := p.holdsRoom(ctx, address, key, value)
			answers <- answer{address: address, holds: holds, err: err}
		}()
	}

	var failed error
	for range addresses {
		a := <-answers
		if a.holds {
			return a.address, nil
		}
		if a.err != nil {
			failed = fmt.Errorf("ask peer %s: %w", a.address, a.err)
		}
	}
	return "", failed
}

// holdsRoom asks one peer whether it holds a room.
func (p *peers) holdsRoom(ctx context.Context, address string, key roomKey, value string) (bool, error) {
	target := url.URL{Scheme: "http", Host: address, Path: peerRoomsPath, RawQuery: url.Values{string(key): {value}}.Encode()}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target.String(), nil)
	if err != nil {
		return false, err
	}
	resp, err := p.transport.RoundTrip(req)
	if err != nil {
		return false, err
	}
	_ = resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusNoContent:
		return true, nil
	case http.StatusNotFound:
		return false, nil
	default:
		return false, fmt.Errorf("unexpected status %d", resp.StatusCode)
	}
}

// handlePeerRooms handles GET /internal/rooms?code=<code> and ?id=<roomId>, with which a peer
// asks for a room: 204 if this server holds it, 404 if not.
func (s *Server) handlePeerRooms(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	var holds bool
	if code := query.Get(string(roomKeyCode)); code != "" {
		_, holds = s.roomManager.GetGameRoomByCode(code)
	} else {
		_, holds = s.roomManager.GetGameRoom(query.Get(string(roomKeyID)))
	}
	if !holds {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// passOn handles a request for a room that this server does not hold, which key names as
// value. It asks the owner that the room directory names first, and all peers if that does not
// find the room. It passes the request on to the room's owner and returns the owner's answer, or
// answers 503 if the owner cannot be found or reached. It reports whether it answered: it
// does not if no peer holds the room, if a peer passed the request on already, or if the
// server has no peers. The caller then answers that there is no such room.
//
// readBody is what the caller has read of the request's body already.
func (s *Server) passOn(w http.ResponseWriter, r *http.Request, readBody []byte, key roomKey, value string) bool {
	if s.peers == nil || len(r.Header.Values(forwardedHeader)) > 0 {
		return false
	}
	owner := s.peers.findKnownOwner(r.Context(), key, value)
	if owner == "" {
		var err error
		if owner, err = s.peers.findOwner(r.Context(), key, value); err != nil {
			refusePassOn(w, r, http.StatusServiceUnavailable, gameServerUnavailableMessage, err)
			return true
		}
	}
	if owner == "" {
		return false
	}

	// Read the rest of the body first, so that a client that sends it badly is not mistaken for an owner
	// that cannot be reached. ContentLength stays: the owner must see the request as it came.
	wholeBody := io.NopCloser(io.MultiReader(bytes.NewReader(readBody), r.Body))
	body, err := io.ReadAll(http.MaxBytesReader(w, wholeBody, maxPassedOnBodyBytes))
	if err != nil {
		refusePassOn(w, r, http.StatusBadRequest, "Invalid request format", fmt.Errorf("read the body: %w", err))
		return true
	}
	r.Body = io.NopCloser(bytes.NewReader(body))

	isWebSocket := false
	proxy := &httputil.ReverseProxy{
		Transport: s.peers.transport,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(&url.URL{Scheme: "http", Host: owner})
			pr.Out.Header.Set(forwardedHeader, "1")
			s.limits.setClient(pr.Out.Header, s.limits.clientOf(pr.In))
		},
		ModifyResponse: func(resp *http.Response) error {
			// The proxy adds the owner's headers to those the handler has set. Two
			// Access-Control-Allow-Origin headers make a browser refuse the answer
			clear(w.Header())
			if resp.StatusCode == http.StatusSwitchingProtocols {
				isWebSocket = true
				log.Printf("Passing on a connection for room %q to %s", value, owner) //nolint:gosec // G706: %q escapes control characters in the room ID
			}
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			refusePassOn(w, r, http.StatusServiceUnavailable, gameServerUnavailableMessage, err)
		},
	}
	proxy.ServeHTTP(w, r)
	if isWebSocket {
		log.Printf("The connection for room %q passed on to %s ended", value, owner) //nolint:gosec // G706: %q escapes control characters in the room ID
	}
	return true
}

// refusePassOn logs why a request could not be passed on, without its query, which can hold
// a player token, and answers it with an error.
func refusePassOn(w http.ResponseWriter, r *http.Request, status int, message string, err error) {
	log.Printf("Could not pass on %s %q: %v", r.Method, r.URL.Path, err) //nolint:gosec // G706: %q escapes control characters in the path; the method is a token
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	writeJSON(w, struct {
		Success bool   `json:"success"`
		Error   string `json:"error"`
	}{Error: message})
}
