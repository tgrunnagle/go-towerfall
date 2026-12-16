package server

import (
	"container/list"
	"log"
	"math"
	"net/http"
	"net/netip"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/time/rate"
)

// clientLimit is something that a client may do only so often or have only so many of. The
// values go into SIEM events.
type clientLimit string

const (
	limitCreate    clientLimit = "create"
	limitJoin      clientLimit = "join"
	limitAccess    clientLimit = "access"
	limitOpenRooms clientLimit = "open_rooms"
)

// clientRates are the limits on how often a client may do something: a burst, which fills
// up again at a steady rate.
var clientRates = map[clientLimit]struct {
	burst  int
	refill rate.Limit
}{
	limitCreate: {burst: 10, refill: rate.Every(time.Minute)},
	limitJoin:   {burst: 20, refill: rate.Every(time.Minute / 20)},
	limitAccess: {burst: 20, refill: rate.Every(time.Minute / 20)},
}

// MaxOpenRoomsPerClient is the most rooms that one client created that may exist at once, with the
// client limits on. A rate alone would let a client collect every room the server has.
const MaxOpenRoomsPerClient = 10

const (
	// maxClients is how many clients are remembered at most
	maxClients = 10_000
	// forgetInterval is the least time between two searches for clients to forget
	forgetInterval = time.Minute
	// reportInterval is the least time between two reports that a client is over a limit
	reportInterval = time.Minute
)

const (
	tooManyRequestsMessage  = "Too many requests, try again later"
	tooManyOpenRoomsMessage = "You have too many open games"
)

// clientLimits counts what each client does. A nil one is for limits that are off:
// it allows everything. It holds addresses, so nothing in it may be logged or sent.
type clientLimits struct {
	// proxyHops is how many proxies there are in front of the server, see clientAddress
	proxyHops int
	now       func() time.Time
	// onOver is called when a client goes over a limit, and at most once per reportInterval
	// while it stays over. mu is held then
	onOver func(clientLimit)

	// mu guards what follows. Its holder takes no other lock of the server
	mu      sync.Mutex
	clients map[netip.Prefix]*list.Element
	// bySeen has the *limitedClient of every client, the one seen last at the front
	bySeen *list.List
	// lastForgot is when forgetIdle last ran
	lastForgot time.Time
}

// limitedClient is what is remembered of one client.
type limitedClient struct {
	address netip.Prefix
	rates   map[clientLimit]*rate.Limiter
	// reportedAt is when the client was last reported for each limit that it went over
	reportedAt map[clientLimit]time.Time
}

func newClientLimits(proxyHops int) *clientLimits {
	return &clientLimits{
		proxyHops: proxyHops,
		now:       time.Now,
		onOver:    func(clientLimit) {},
		clients:   make(map[netip.Prefix]*list.Element),
		bySeen:    list.New(),
	}
}

// WithClientLimits turns the client limits on for a server behind the given number of
// proxies that add the address they were called from to X-Forwarded-For. They are off by
// default.
func WithClientLimits(proxyHops int) ServerOption {
	return func(s *Server) {
		s.limits = newClientLimits(proxyHops)
	}
}

// ClientLimitOptions returns the options that turn the client limits on if value, that of
// RateLimitProxyHopsEnvVar, is not empty. It logs whether they are on. With an invalid value
// it returns an error, and the server must not start: the limits would be off, or wrong,
// where somebody relies on them.
func ClientLimitOptions(value string) ([]ServerOption, error) {
	if value == "" {
		log.Printf("Client limits are off (%s is not set)", RateLimitProxyHopsEnvVar)
		return nil, nil
	}
	proxyHops, err := parseProxyHops(value)
	if err != nil {
		return nil, err
	}
	log.Printf("Client limits are on (%s=%d)", RateLimitProxyHopsEnvVar, proxyHops)
	return []ServerOption{WithClientLimits(proxyHops)}, nil
}

// clientOf returns the client that a request comes from, or the zero value if the limits
// are off.
func (l *clientLimits) clientOf(r *http.Request) netip.Prefix {
	if l == nil {
		return netip.Prefix{}
	}
	return clientAddress(r, l.proxyHops)
}

// setClient makes a request that this server passes on come from client for the peer that
// gets it, which looks for the client in the same place. It cannot without proxies in front
// of the servers: the peer then takes the address of the connection, which is this server's.
func (l *clientLimits) setClient(header http.Header, client netip.Prefix) {
	if l == nil || l.proxyHops == 0 {
		return
	}
	entries := slices.Repeat([]string{client.Addr().String()}, l.proxyHops)
	header.Set("X-Forwarded-For", strings.Join(entries, ", "))
}

// count counts one use towards a limit of a client. If the client is over the limit it
// counts nothing, reports that, and returns how long until the next use is allowed, which
// is never 0. Otherwise it returns 0, and giveBack undoes the count.
func (l *clientLimits) count(client netip.Prefix, limit clientLimit) (giveBack func(), wait time.Duration) {
	if l == nil {
		return func() {}, 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	known := l.seen(client, now)
	limiter := known.rates[limit]
	// A reservation that has to wait would change what a later CancelAt of another restores
	missing := 1 - limiter.TokensAt(now)
	if needed := time.Duration(missing / float64(limiter.Limit()) * float64(time.Second)); needed > 0 {
		l.report(known, limit, now)
		return nil, needed
	}
	use := limiter.ReserveN(now, 1)
	return func() { use.CancelAt(now) }, 0
}

// reportOpenRooms reports that a client went over the limit of MaxOpenRoomsPerClient.
func (l *clientLimits) reportOpenRooms(client netip.Prefix) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	l.report(l.seen(client, now), limitOpenRooms, now)
}

// report reports that a client went over a limit, unless it was reported for that within
// reportInterval. The caller must hold mu.
func (l *clientLimits) report(client *limitedClient, limit clientLimit, now time.Time) {
	if last, wasReported := client.reportedAt[limit]; wasReported && now.Sub(last) < reportInterval {
		return
	}
	client.reportedAt[limit] = now
	l.onOver(limit)
}

// seen returns what is remembered of a client that has just been seen, and forgets others
// to make room. The caller must hold mu.
func (l *clientLimits) seen(client netip.Prefix, now time.Time) *limitedClient {
	if now.Sub(l.lastForgot) >= forgetInterval {
		l.forgetIdle(now)
	}
	if element, isKnown := l.clients[client]; isKnown {
		l.bySeen.MoveToFront(element)
		return element.Value.(*limitedClient)
	}
	if l.bySeen.Len() >= maxClients {
		l.forget(l.bySeen.Back())
	}
	known := &limitedClient{
		address:    client,
		rates:      make(map[clientLimit]*rate.Limiter, len(clientRates)),
		reportedAt: make(map[clientLimit]time.Time),
	}
	for limit, r := range clientRates {
		known.rates[limit] = rate.NewLimiter(r.refill, r.burst)
	}
	l.clients[client] = l.bySeen.PushFront(known)
	return known
}

// forgetIdle forgets the clients that a new one would not differ from. The caller must hold
// mu.
func (l *clientLimits) forgetIdle(now time.Time) {
	l.lastForgot = now
	for element := l.bySeen.Back(); element != nil; {
		next := element.Prev()
		if element.Value.(*limitedClient).isIdle(now) {
			l.forget(element)
		}
		element = next
	}
}

// forget forgets a client. The caller must hold mu.
func (l *clientLimits) forget(element *list.Element) {
	l.bySeen.Remove(element)
	delete(l.clients, element.Value.(*limitedClient).address)
}

// isIdle reports whether every limit of the client has filled up again, and no report is so
// recent that it holds up the next.
func (c *limitedClient) isIdle(now time.Time) bool {
	for _, last := range c.reportedAt {
		if now.Sub(last) < reportInterval {
			return false
		}
	}
	for _, limiter := range c.rates {
		if limiter.TokensAt(now) < float64(limiter.Burst()) {
			return false
		}
	}
	return true
}

// setRetryAfter sets the Retry-After header to wait, in whole seconds rounded up.
func setRetryAfter(w http.ResponseWriter, wait time.Duration) {
	w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(wait.Seconds()))))
}
