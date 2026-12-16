package server

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestClientAddress(t *testing.T) {
	t.Parallel()

	const (
		ipv4Connection = "192.0.2.1:4321"
		ipv6Connection = "[2001:db8:1:2:3:4:5:6]:4321"
	)
	tests := []struct {
		name       string
		connection string
		// forwardedFor holds one entry for each X-Forwarded-For line
		forwardedFor []string
		hops         int
		want         string
	}{
		{"no hops, IPv4", ipv4Connection, nil, 0, "192.0.2.1/32"},
		{"no hops, IPv6", ipv6Connection, nil, 0, "2001:db8:1:2::/64"},
		{"no hops, IPv4-mapped", "[::ffff:192.0.2.1]:4321", nil, 0, "192.0.2.1/32"},
		{"no hops, IPv6 with a zone", "[fe80::1%eth0]:4321", nil, 0, "fe80::/64"},
		{"no hops, header made up by the client", ipv4Connection, []string{"198.51.100.1"}, 0, "192.0.2.1/32"},
		{"no hops, no address", "", []string{"198.51.100.1"}, 0, "::/64"},

		{"one hop, IPv4", ipv4Connection, []string{"198.51.100.1"}, 1, "198.51.100.1/32"},
		{"one hop, IPv6", ipv4Connection, []string{"2001:db8:a:b:c:d:e:f"}, 1, "2001:db8:a:b::/64"},
		{"one hop, IPv4-mapped", ipv4Connection, []string{"::ffff:198.51.100.1"}, 1, "198.51.100.1/32"},
		{"one hop, IPv4-mapped in hex", ipv4Connection, []string{"::ffff:c633:6401"}, 1, "198.51.100.1/32"},
		{"one hop, entries made up by the client", ipv4Connection, []string{"203.0.113.1, 203.0.113.2, 198.51.100.1"}, 1, "198.51.100.1/32"},
		{"one hop, line made up by the client", ipv4Connection, []string{"203.0.113.1", "198.51.100.1"}, 1, "198.51.100.1/32"},

		{"two hops", ipv4Connection, []string{"198.51.100.1, 203.0.113.9"}, 2, "198.51.100.1/32"},
		{"two hops, IPv6", ipv4Connection, []string{"2001:db8:a:b::1, 203.0.113.9"}, 2, "2001:db8:a:b::/64"},
		{"two hops, no spaces", ipv4Connection, []string{"198.51.100.1,203.0.113.9"}, 2, "198.51.100.1/32"},
		{"two hops, one line each", ipv4Connection, []string{"198.51.100.1", "203.0.113.9"}, 2, "198.51.100.1/32"},
		{"two hops, entries and lines made up by the client", ipv4Connection, []string{"203.0.113.1", "203.0.113.2, 198.51.100.1", "203.0.113.9"}, 2, "198.51.100.1/32"},

		{"one hop, no header", ipv4Connection, nil, 1, "192.0.2.1/32"},
		{"one hop, empty header", ipv4Connection, []string{""}, 1, "192.0.2.1/32"},
		{"two hops, one entry", ipv4Connection, []string{"198.51.100.1"}, 2, "192.0.2.1/32"},
		{"two hops, one entry, IPv6 connection", ipv6Connection, []string{"198.51.100.1"}, 2, "2001:db8:1:2::/64"},
		{"one hop, no IP address", ipv4Connection, []string{"198.51.100.1, unknown"}, 1, "192.0.2.1/32"},
		{"one hop, IP address with a port", ipv4Connection, []string{"198.51.100.1:80"}, 1, "192.0.2.1/32"},
		{"one hop, empty last entry", ipv4Connection, []string{"198.51.100.1,"}, 1, "192.0.2.1/32"},
		{"two hops, no IP address, but one further left", ipv4Connection, []string{"198.51.100.1, unknown, 203.0.113.9"}, 2, "192.0.2.1/32"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r := httptest.NewRequest(http.MethodPost, "/api/createGame", nil)
			r.RemoteAddr = tt.connection
			for _, line := range tt.forwardedFor {
				r.Header.Add("X-Forwarded-For", line)
			}
			if got := clientAddress(r, tt.hops).String(); got != tt.want {
				t.Errorf("client %s, want %s", got, tt.want)
			}
		})
	}

	t.Run("IPv6 addresses in one /64 and in two", func(t *testing.T) {
		t.Parallel()
		client := func(address string) string {
			r := httptest.NewRequest(http.MethodPost, "/api/createGame", nil)
			r.Header.Set("X-Forwarded-For", address)
			return clientAddress(r, 1).String()
		}
		first := client("2001:db8:0:1::1")
		if same := client("2001:db8:0:1:ffff:ffff:ffff:ffff"); same != first {
			t.Errorf("two addresses in one /64 are the clients %s and %s, want one", first, same)
		}
		if other := client("2001:db8:0:2::1"); other == first {
			t.Errorf("addresses in two /64s are one client, %s", first)
		}
	})
}
