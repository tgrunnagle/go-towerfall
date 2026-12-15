// Package siemexport sends the server's SIEM events to a SIEM endpoint: an OTLP/HTTP
// receiver that feeds a security monitoring system.
package siemexport

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/url"
	"strings"
	"time"

	"go-ws-server/pkg/server"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlplog/otlploghttp"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	"go.opentelemetry.io/otel/sdk/resource"
)

// EndpointEnvVar is the environment variable, an OpenTelemetry standard, that sets the SIEM
// endpoint: the base URL of the receiver, such as http://collector.siem.svc:4318.
const EndpointEnvVar = "OTEL_EXPORTER_OTLP_ENDPOINT"

const (
	// maxQueuedEvents is how many events wait at most. Beyond it the oldest are dropped
	maxQueuedEvents = 2048
	maxBatchEvents  = 512
	batchInterval   = time.Second

	// failureLogInterval is the least time between two logged export failures
	failureLogInterval = time.Minute
	// maxLoggedErrorBytes is how much of an export error is logged
	maxLoggedErrorBytes = 300
)

// errEndpoint does not name the URL, which could hold a password.
var errEndpoint = errors.New(EndpointEnvVar + " is not an absolute http or https URL with a host")

// ServerOptions returns the options that make a server send its SIEM events to endpoint, the
// value of EndpointEnvVar. There are none, and no exporter, if it is empty or only spaces,
// nor if it is invalid, which is logged: a wrong setting must not keep games from running.
func ServerOptions(endpoint string) []server.ServerOption {
	provider, err := newLoggerProvider(endpoint)
	if err != nil {
		log.Printf("SIEM events are off: %q", err.Error())
		return nil
	}
	if provider == nil {
		return nil
	}
	log.Printf("SIEM events are on (%s is set)", EndpointEnvVar)
	return []server.ServerOption{server.WithLoggerProvider(provider)}
}

// newLoggerProvider returns a provider that sends records to endpoint in batches, from a
// goroutine of its own. It returns nil if endpoint is empty or only spaces.
func newLoggerProvider(endpoint string) (*sdklog.LoggerProvider, error) {
	endpoint = strings.TrimSpace(endpoint)
	if endpoint == "" {
		return nil, nil
	}
	target, err := logsURL(endpoint)
	if err != nil {
		return nil, err
	}
	// With WithEndpointURL the exporter reads no URL from the environment
	exporter, err := otlploghttp.New(context.Background(), otlploghttp.WithEndpointURL(target))
	if err != nil {
		return nil, fmt.Errorf("create the exporter: %w", err)
	}
	return sdklog.NewLoggerProvider(
		sdklog.WithResource(resource.NewSchemaless(
			attribute.String("service.name", "towerfall-backend"),
			attribute.String("service.instance.id", uuid.New().String()),
		)),
		sdklog.WithProcessor(sdklog.NewBatchProcessor(&failureLogger{Exporter: exporter},
			sdklog.WithMaxQueueSize(maxQueuedEvents),
			sdklog.WithExportMaxBatchSize(maxBatchEvents),
			sdklog.WithExportInterval(batchInterval),
		)),
	), nil
}

// logsURL returns the URL that logs are posted to for the base URL endpoint. The exporter
// does not check its URL: it replaces one it cannot parse with https://localhost:4318.
func logsURL(endpoint string) (string, error) {
	base, err := url.Parse(endpoint)
	if err != nil || (base.Scheme != "http" && base.Scheme != "https") || base.Hostname() == "" {
		return "", errEndpoint
	}
	return base.JoinPath("v1", "logs").String(), nil
}

// failureLogger is an exporter that logs failures, at most one per failureLogInterval, and
// hides them from its caller. The batch processor would pass them to OpenTelemetry's global
// error handler, which logs every one as it is. They hold the body of the response, so
// whoever answers could forge lines in the log.
type failureLogger struct {
	sdklog.Exporter
	// lastLogged needs no lock: the batch processor makes one call at a time
	lastLogged time.Time
}

// Export exports records. It always returns nil.
func (e *failureLogger) Export(ctx context.Context, records []sdklog.Record) error {
	err := e.Exporter.Export(ctx, records)
	if err == nil || (!e.lastLogged.IsZero() && time.Since(e.lastLogged) < failureLogInterval) {
		return nil
	}
	e.lastLogged = time.Now()
	message := err.Error()
	if len(message) > maxLoggedErrorBytes {
		message = message[:maxLoggedErrorBytes] + "..."
	}
	log.Printf("Failed to export SIEM events (logged at most once per %v): %q", failureLogInterval, message)
	return nil
}
