# Movie Rating Predictor - AI/ML Application with Docker Deployment

A full-stack machine learning application that predicts movie ratings using a Random Forest model. Built with FastAPI backend, React frontend, and deployed using Docker containers on Google Cloud VM.

## Project Overview

This application demonstrates:
- Machine learning model training and deployment
- RESTful API development with FastAPI
- React frontend with Material-UI
- Docker containerization
- Multi-service deployment on Google Cloud

### Technology Stack
- **Backend**: Python, FastAPI, scikit-learn, pandas
- **Frontend**: React, Material-UI, JavaScript
- **Machine Learning**: Random Forest Regressor
- **Deployment**: Docker, Docker Compose, Google Compute Engine
- **Dataset**: MovieLens dataset

## Architecture

```
┌─────────────────┐    HTTP/REST    ┌─────────────────┐
│   React Frontend│◄───────────────►│FastAPI Backend  │
│   (Port 3000)   │                 │   (Port 8000)   │
└─────────────────┘                 └─────────────────┘
                                             │
                                             ▼
                                    ┌─────────────────┐
                                    │  ML Model       │
                                    │  (Random Forest)│
                                    └─────────────────┘
```

## Project Structure

```
movie-rating-lab/
├── backend/                     # Python FastAPI backend
│   ├── main.py                 # FastAPI application
│   ├── model_trainer.py        # ML model training
│   ├── feature_extractor.py    # Feature engineering
│   ├── data_loader.py          # Dataset handling
│   ├── requirements.txt        # Python dependencies
│   ├── Dockerfile              # Backend container config
│   ├── models/                 # Trained ML models
│   │   ├── random_forest_model.pkl
│   │   ├── feature_scaler.pkl
│   │   └── model_metadata.json
│   └── data/                   # Dataset (not in git)
├── frontend/                   # React frontend
│   ├── src/
│   │   ├── App.js              # Main React component
│   │   ├── App.css             # Styling
│   │   └── index.js            # React entry point
│   ├── public/
│   │   └── index.html          # HTML template
│   ├── package.json            # Node.js dependencies
│   └── Dockerfile              # Frontend container config
├── docker-compose.yml          # Multi-service orchestration
└── README.md                   # This file
```

## Machine Learning Model

### Model Details
- **Algorithm**: Random Forest Regressor
- **Input Features**: Movie genres, release year, expected popularity
- **Output**: Predicted rating (0.5 to 5.0 stars)
- **Accuracy**: 85%+ within ±0.5 stars
- **Dataset**: MovieLens (movies, ratings, tags)

### Features Used
- Genre one-hot encoding (Action, Comedy, Drama, etc.)
- Release year and movie age
- Expected rating count (popularity proxy)
- User-generated tags
- Engineered features (genre combinations, era classifications)

## Local Development

### Prerequisites
- Python 3.11+
- Node.js 18+
- Docker and Docker Compose

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/movie-rating-lab.git
   cd movie-rating-lab
   ```

2. **Setup backend**
   ```bash
   cd backend
   pip install -r requirements.txt
   
   # Place your dataset in backend/data/
   # Train the model
   python model_trainer.py
   cd ..
   ```

3. **Setup frontend**
   ```bash
   cd frontend
   npm install
   npm start  # Development server
   cd ..
   ```

4. **Run with Docker**
   ```bash
   docker-compose up --build -d
   ```

### Local Access
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Documentation: http://localhost:8000/docs

## Google Cloud VM Deployment

### Step 1: Create Google Cloud Project

```bash
# Install Google Cloud CLI
# Download from: https://cloud.google.com/sdk/docs/install

# Authenticate
gcloud auth login

# Create project
gcloud projects create movie-rating-vm-demo

# Set active project
gcloud config set project movie-rating-vm-demo

# Enable required APIs
gcloud services enable compute.googleapis.com
```

### Step 2: Create Virtual Machine

```bash
# Create VM instance
gcloud compute instances create movie-rating-vm \
    --zone=us-central1-a \
    --machine-type=e2-standard-2 \
    --image-family=ubuntu-2204-lts \
    --image-project=ubuntu-os-cloud \
    --boot-disk-size=20GB \
    --tags=http-server,https-server

# Configure firewall rules
gcloud compute firewall-rules create allow-frontend \
    --allow tcp:3000 \
    --source-ranges 0.0.0.0/0 \
    --description "Allow frontend port 3000"

gcloud compute firewall-rules create allow-backend \
    --allow tcp:8000 \
    --source-ranges 0.0.0.0/0 \
    --description "Allow backend port 8000"

# Get VM external IP
gcloud compute instances list
```

### Step 3: Setup VM Environment

```bash
# SSH into VM
gcloud compute ssh movie-rating-vm --zone=us-central1-a

# Install Docker and dependencies
sudo apt update
sudo apt install -y docker.io docker-compose git curl
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER

# Exit and reconnect for group permissions
exit
gcloud compute ssh movie-rating-vm --zone=us-central1-a
```

### Step 4: Deploy Application

```bash
# Clone your repository
git clone https://github.com/yourusername/movie-rating-lab.git
cd movie-rating-lab

# Get VM external IP
EXTERNAL_IP=$(curl -s ifconfig.me)
echo "VM External IP: $EXTERNAL_IP"

# Update docker-compose.yml with external IP
sed -i "s/localhost:8000/$EXTERNAL_IP:8000/g" docker-compose.yml
```

### Step 5: Upload Dataset and Train Model (If Needed)

```bash
# Upload dataset and train on VM
# Upload dataset to VM:
gcloud compute scp --recurse ./backend/data movie-rating-vm:~/movie-rating-lab/backend/ --zone=us-central1-a

# On VM, train the model:
cd backend
pip install -r requirements.txt
python model_trainer.py
cd ..
```

### Step 6: Build and Deploy Containers

```bash
# Build and start all services
docker-compose up --build -d

# Check container status
docker-compose ps

# Check logs if needed
docker-compose logs -f
```

### Step 7: Test Deployment

```bash
# Test backend
curl http://localhost:8000/health
curl http://$EXTERNAL_IP:8000/health

# Test frontend
curl http://localhost:3000
curl http://$EXTERNAL_IP:3000
```

## Access Your Application

After successful deployment:
- **Frontend**: http://YOUR_VM_EXTERNAL_IP:3000
- **Backend API**: http://YOUR_VM_EXTERNAL_IP:8000
- **API Documentation**: http://YOUR_VM_EXTERNAL_IP:8000/docs

## API Endpoints

### Core Endpoints
- `GET /` - Health check and API information
- `GET /health` - Detailed health status
- `GET /genres` - Available movie genres
- `GET /model/info` - Model performance metrics
- `POST /predict` - Predict movie rating

### Example API Usage
```bash
# Get available genres
curl http://YOUR_VM_IP:8000/genres

# Predict movie rating
curl -X POST http://YOUR_VM_IP:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Die Hard",
    "release_year": 2007,
    "genres": ["Action", "Adventure"],
    "expected_rating_count": 2000
  }'
```

## Management Commands

### Container Management
```bash
# View running containers
docker-compose ps

# View logs
docker-compose logs -f backend
docker-compose logs -f frontend

# Restart services
docker-compose restart

# Stop services
docker-compose down

# Update and redeploy
git pull
docker-compose up --build -d
```

### VM Management
```bash
# SSH to VM
gcloud compute ssh movie-rating-vm --zone=us-central1-a

# Start VM
gcloud compute instances start movie-rating-vm --zone=us-central1-a

# Get VM status
gcloud compute instances list
```

## Troubleshooting

### Common Issues

1. **Frontend can't reach backend**
   ```bash
   # Check if REACT_APP_API_URL is set correctly
   docker exec movie-rating-frontend env | grep REACT_APP_API_URL
   
   # Should show your external IP, not localhost
   ```

2. **Containers not starting**
   ```bash
   # Check logs for errors
   docker-compose logs
   
   # Check if ports are available
   sudo netstat -tlnp | grep -E ':(3000|8000)'
   ```

3. **Model not found errors**
   ```bash
   # Check if model files exist
   ls -la backend/models/
   
   # Retrain if necessary
   cd backend && python model_trainer.py
   ```

4. **Port access denied**
   ```bash
   # Check firewall rules
   gcloud compute firewall-rules list
   
   # Verify VM tags
   gcloud compute instances describe movie-rating-vm --zone=us-central1-a
   ```

### Debug Commands
```bash
# Check Docker daemon status
sudo systemctl status docker

# Check container health
docker inspect movie-rating-backend | grep -A 5 Health

# Test network connectivity
docker network ls
docker network inspect movie-rating-lab_default
```

## Cleanup

### Delete VM and Resources
```bash
# Delete VM
gcloud compute instances delete movie-rating-vm --zone=us-central1-a

# Delete firewall rules
gcloud compute firewall-rules delete allow-frontend
gcloud compute firewall-rules delete allow-backend

# Delete entire project (removes everything)
gcloud projects delete movie-rating-vm-demo
```
