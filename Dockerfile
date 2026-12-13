FROM node:22-alpine AS build
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM node:22-alpine AS runtime
ENV NODE_ENV=production
WORKDIR /app
COPY --from=build /app/web/dist ./dist
COPY web/server.mjs ./server.mjs
EXPOSE 10000
CMD ["node", "server.mjs"]
