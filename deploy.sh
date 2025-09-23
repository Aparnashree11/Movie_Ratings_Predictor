set -e  # Exit on any error

COMPOSE_FILE="docker-compose.simple.yml"

echo -e "Simple Docker Deployment for Movie Rating App"
echo "=================================================="

# Check if Docker is running
echo -e "Checking Docker..."
if ! docker info > /dev/null 2>&1; then
    echo -e "Docker is not running. Please start Docker first."
    exit 1
fi
echo -e "Docker is running"

# Check if Docker Compose is available
echo -e "Checking Docker Compose..."
if ! command -v docker-compose > /dev/null 2>&1; then
    echo -e "Docker Compose is not installed"
    exit 1
fi
echo -e "Docker Compose is available"

# Check if trained model exists
echo -e "Checking for trained model..."
if [ ! -f "backend/models/random_forest_model.pkl" ]; then
    echo -e "No trained model found!"
    echo "Please run: cd backend && python model_trainer.py"
    exit 1
fi
echo -e "Trained model found"

# Stop any existing containers
echo -e "Stopping any existing containers..."
docker-compose -f $COMPOSE_FILE down 2>/dev/null || true

# Build and start the containers
echo -e "Building and starting containers..."
docker-compose -f $COMPOSE_FILE up -d --build

# Wait for services
echo -e "Waiting for services to start..."
sleep 10

# Check if backend is responding
echo -e "Testing backend..."
for i in {1..30}; do
    if curl -s http://localhost:8000/health > /dev/null; then
        echo -e "$Backend is running!"
        break
    fi
    if [ $i -eq 30 ]; then
        echo -e "Backend failed to start"
        docker-compose -f $COMPOSE_FILE logs backend
        exit 1
    fi
    sleep 2
done

# Check if frontend is responding
echo -e "Testing frontend..."
for i in {1..20}; do
    if curl -s http://localhost:3000 > /dev/null; then
        echo -e "Frontend is running!"
        break
    fi
    if [ $i -eq 20 ]; then
        echo -e "Frontend failed to start"
        docker-compose -f $COMPOSE_FILE logs frontend
        exit 1
    fi
    sleep 2
done

# Show running containers
echo -e "\nRunning containers:"
docker-compose -f $COMPOSE_FILE ps

# Show success message
echo -e "\nDeployment successful!"
echo "================================"
echo -e "Frontend: http://localhost:3000"
echo -e "Backend: http://localhost:8000"
echo -e "API Docs: http://localhost:8000/docs"
echo "================================"

echo -e "\nUseful commands:"
echo "View logs:        docker-compose -f $COMPOSE_FILE logs -f"
echo "Stop services:    docker-compose -f $COMPOSE_FILE down"
echo "Restart services: docker-compose -f $COMPOSE_FILE restart"
echo "Check status:     docker-compose -f $COMPOSE_FILE ps"

echo -e "\nThe app is now running! Open http://localhost:3000 in your browser"