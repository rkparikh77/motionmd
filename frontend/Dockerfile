FROM node:20-alpine

WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm install

COPY . .

EXPOSE 3000

# VITE_API_TARGET is set by docker-compose so the Vite proxy hits the backend service
ENV VITE_API_TARGET=http://backend:8000

CMD ["npm", "run", "dev"]
