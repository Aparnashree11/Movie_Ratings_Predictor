FROM node:18-alpine

# Set working directory
WORKDIR /app

# Copy package files
COPY package*.json ./

# Install dependencies
RUN npm install

# Copy source code
COPY . .

# Set environment variable for API URL
ENV REACT_APP_API_URL=http://localhost:8000

# Build the React app
RUN npm run build

# Install serve to run the built app
RUN npm install -g serve

# Set environment variables
ENV PORT=3000

# Expose port
EXPOSE 3000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:3000 || exit 1

# Serve the built React app
CMD ["serve", "-s", "build", "-l", "3000"]