FROM node:20-slim

WORKDIR /app

COPY apps/web/package.json apps/web/package-lock.json apps/web/
RUN cd apps/web && npm ci

COPY apps/web/ apps/web/

# Empty VITE_API_URL => same-origin /api/v1 via the nginx proxy below.
# Pass --build-arg VITE_API_URL=https://<api-host>/api/v1 for split deploys.
ARG VITE_API_URL=
ENV VITE_API_URL=$VITE_API_URL
RUN cd apps/web && npm run build

FROM nginx:alpine
COPY --from=0 /app/apps/web/dist /usr/share/nginx/html
COPY infra/docker/nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
