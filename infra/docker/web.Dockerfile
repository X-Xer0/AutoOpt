FROM node:20-slim

WORKDIR /app

COPY apps/web/package.json apps/web/
RUN cd apps/web && npm install

COPY apps/web/ apps/web/

RUN cd apps/web && npm run build

FROM nginx:alpine
COPY --from=0 /app/apps/web/dist /usr/share/nginx/html
COPY infra/docker/nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
