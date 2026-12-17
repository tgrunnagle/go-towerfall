FROM golang:1.27.5-alpine3.25 AS build

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN CGO_ENABLED=0 go build -o main .

# The runtime image carries the binary and its map files, and no Go toolchain.
FROM alpine:3.25.1

# 3.25.1 still ships busybox 1.38.0-r9, which has CVE-2026-38753 (fixed in r10).
# Remove this once the base image ships the fixed packages.
RUN apk upgrade --no-cache busybox busybox-binsh ssl_client

WORKDIR /app

COPY --from=build /app/main ./main
# game_maps finds its meta/ directory next to the source path compiled into the
# binary (runtime.Caller), so the files keep the path they had in the build stage.
COPY --from=build /app/pkg/server/game_maps/meta ./pkg/server/game_maps/meta

# Numeric, so that Kubernetes can tell it is not root
USER 10001:10001

EXPOSE 4000

CMD ["./main"]
