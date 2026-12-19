FROM node:24-alpine AS build

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM nginx:alpine

# The base image still ships busybox 1.37.0-r31 and zlib 1.3.2-r1, which have fixable
# High or Critical CVEs (CVE-2026-38753, CVE-2026-4738 among them). Remove this once
# the base image ships the fixed packages.
RUN apk upgrade --no-cache busybox busybox-binsh ssl_client zlib

COPY --from=build /app/build /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

# nginx writes its temporary files to /var/cache/nginx and its pid file to /run.
# 101 is the nginx user of the base image; numeric, so that Kubernetes can tell
# it is not root.
RUN chown 101:101 /var/cache/nginx /run
USER 101:101

EXPOSE 4001
CMD ["nginx", "-g", "daemon off;"]
