package server

import (
	"fmt"
	"net/http"
	"net/netip"
	"strconv"
	"strings"
)

// RateLimitProxyHopsEnvVar is the environment variable that turns the client limits on. It
// holds the proxy hops: how many proxies between the internet and the server add the address
// they were called from to X-Forwarded-For.
const RateLimitProxyHopsEnvVar = "RATE_LIMIT_PROXY_HOPS"

// maxProxyHops is the most proxy hops that can be set.
const maxProxyHops = 5

// clientIPv6Bits is how much of an IPv6 address makes a client. One host usually has a whole
// /64 network to pick addresses from.
const clientIPv6Bits = 64

// parseProxyHops returns the proxy hops that value, that of RateLimitProxyHopsEnvVar, sets.
// The value must not be empty. It has to be the number as Go writes it, so "+1" is invalid.
func parseProxyHops(value string) (int, error) {
	proxyHops, err := strconv.Atoi(value)
	if err != nil || strconv.Itoa(proxyHops) != value || proxyHops < 0 || proxyHops > maxProxyHops {
		return 0, fmt.Errorf("%s is %q, want a whole number from 0 to %d, or nothing to turn the client limits off", RateLimitProxyHopsEnvVar, value, maxProxyHops)
	}
	return proxyHops, nil
}

// clientAddress returns the client that a request comes from: an IPv4 address, or the /64
// network of an IPv6 address. With proxyHops proxies in front of the server it is the
// proxyHops-th entry of X-Forwarded-For from the right, since each proxy adds one on the
// right. Whatever is further left came with the request, so the client can make it up. The
// client is the address of the connection if there are no proxies, too few entries, or no IP
// address in that entry.
func clientAddress(r *http.Request, proxyHops int) netip.Prefix {
	if proxyHops > 0 {
		entries := strings.Split(strings.Join(r.Header.Values("X-Forwarded-For"), ","), ",")
		if len(entries) >= proxyHops {
			if address, err := netip.ParseAddr(strings.TrimSpace(entries[len(entries)-proxyHops])); err == nil {
				return clientNetwork(address)
			}
		}
	}
	// net/http always sets an address and port. Requests without one share a client
	connection, err := netip.ParseAddrPort(r.RemoteAddr)
	if err != nil {
		return clientNetwork(netip.IPv6Unspecified())
	}
	return clientNetwork(connection.Addr())
}

// clientNetwork returns the client that has a valid address.
func clientNetwork(address netip.Addr) netip.Prefix {
	address = address.Unmap()
	bits := clientIPv6Bits
	if address.Is4() {
		bits = address.BitLen()
	}
	// PrefixFrom would keep the zone of an address. Prefix drops it, and fails only if there
	// are too many bits
	network, _ := address.Prefix(bits)
	return network
}
