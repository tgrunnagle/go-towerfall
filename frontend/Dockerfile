FROM node:24-alpine AS build

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/build /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

# nginx writes its temporary files to /var/cache/nginx and its pid file to /run.
# 101 is the nginx user of the base image; numeric, so that Kubernetes can tell
# it is not root.
RUN chown 101:101 /var/cache/nginx /run
USER 101:101

EXPOSE 4001
CMD ["nginx", "-g", "daemon off;"]
