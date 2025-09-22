from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import uvicorn
import logging
from pathlib import Path

# Import our model trainer (only for loading pre-trained model)
from model_trainer import MovieRatingPredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Movie Rating Predictor API",
    description="A production-ready ML API to predict movie ratings. Model is pre-trained and ready for predictions.",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
predictor = None
available_genres = []
model_info = {}

# Pydantic models for request/response
class MovieFeatures(BaseModel):
    title: str
    release_year: int
    genres: List[str]  # List of genres like ["Action", "Comedy"]
    expected_rating_count: Optional[int] = 100
    
    class Config:
        json_schema_extra = {
            "example": {
                "title": "Awesome Action Movie",
                "release_year": 2020,
                "genres": ["Action", "Thriller"],
                "expected_rating_count": 150
            }
        }

class PredictionResponse(BaseModel):
    predicted_rating: float
    confidence_info: Dict
    input_features: Dict
    
class ModelInfo(BaseModel):
    status: str
    model_performance: Dict
    available_genres: List[str]
    model_metadata: Optional[Dict] = None

class HealthResponse(BaseModel):
    status: str
    message: str
    model_loaded: bool
    endpoints: Dict

@app.on_event("startup")
async def startup_event():
    """Load the pre-trained model when the API starts"""
    global predictor, available_genres, model_info
    
    logger.info("🚀 Starting Movie Rating Predictor API...")
    
    try:
        # Check if pre-trained model exists
        model_path = Path("models")
        if not model_path.exists() or not (model_path / "random_forest_model.pkl").exists():
            logger.error("❌ No pre-trained model found!")
            logger.error("📋 Please run 'python train_model_offline.py' first to train the model")
            raise FileNotFoundError("Pre-trained model not found. Run training script first.")
        
        # Load pre-trained model
        logger.info("📥 Loading pre-trained model...")
        predictor = MovieRatingPredictor()
        predictor.load_model()
        
        # Extract available genres from model
        if 'feature_columns' in predictor.model_metadata:
            available_genres = [
                col.replace('genre_', '') 
                for col in predictor.model_metadata['feature_columns'] 
                if col.startswith('genre_')
            ]
        
        # Store model info
        test_metrics = predictor.model_metadata.get('test_metrics', {})
        model_info = {
            "model_type": "Random Forest Regressor",
            "test_rmse": test_metrics.get('rmse', 'N/A'),
            "test_r2": test_metrics.get('r2_score', 'N/A'),
            "test_mae": test_metrics.get('mae', 'N/A'),
            "accuracy_within_0_5_stars": test_metrics.get('accuracy_within_0_5_stars', 'N/A'),
            "feature_count": predictor.model_metadata.get('feature_count', 'N/A'),
            "training_samples": predictor.model_metadata.get('data_split', {}).get('train_samples', 'N/A')
        }
        
        logger.info("✅ Model loaded successfully!")
        logger.info(f"📊 Model Performance: RMSE={model_info['test_rmse']}, R²={model_info['test_r2']}")
        logger.info(f"🎯 Accuracy within ±0.5 stars: {model_info['accuracy_within_0_5_stars']}%")
        logger.info(f"🎬 Available genres: {len(available_genres)}")
        
    except Exception as e:
        logger.error(f"💥 Failed to load model: {str(e)}")
        logger.error("⚠️  API will start but predictions will fail until model is available")
        # Don't crash the API, but predictions will fail

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint with API information"""
    return HealthResponse(
        status="healthy",
        message="Movie Rating Predictor API is running!",
        model_loaded=predictor is not None,
        endpoints={
            "predict": "/predict - Predict movie rating",
            "predict_batch": "/predict/batch - Batch predictions",
            "genres": "/genres - Get available genres",
            "model_info": "/model/info - Get model information",
            "health": "/health - Detailed health check"
        }
    )

@app.get("/health")
async def health_check():
    """Detailed health check endpoint"""
    if predictor is None:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": "Model not loaded. Please ensure pre-trained model exists.",
            "instruction": "Run 'python train_model_offline.py' to create the model"
        }
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_performance": model_info,
        "ready_for_predictions": True
    }

@app.get("/genres")
async def get_available_genres():
    """Get list of available movie genres for predictions"""
    if not available_genres:
        # Fallback genres if model not loaded
        default_genres = [
            "Action", "Adventure", "Animation", "Children", "Comedy", 
            "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
            "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", 
            "Thriller", "War", "Western"
        ]
        return {
            "genres": default_genres,
            "source": "default",
            "note": "Model not loaded, showing default genres"
        }
    
    return {
        "genres": available_genres,
        "source": "trained_model",
        "count": len(available_genres)
    }

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get detailed information about the loaded model"""
    if predictor is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not loaded. Please ensure pre-trained model exists."
        )
    
    return ModelInfo(
        status="loaded",
        model_performance=model_info,
        available_genres=available_genres,
        model_metadata={
            "feature_count": predictor.model_metadata.get('feature_count'),
            "model_params": predictor.model_metadata.get('model_params'),
            "data_split": predictor.model_metadata.get('data_split'),
            "overfitting_analysis": predictor.model_metadata.get('overfitting_analysis')
        }
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_rating(movie: MovieFeatures):
    """Predict movie rating based on input features"""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the model has been trained and saved properly."
        )
    
    try:
        # Convert input to feature dictionary
        features_dict = {}
        
        # Basic features
        features_dict['release_year'] = movie.release_year
        features_dict['movie_age'] = 2024 - movie.release_year
        features_dict['genre_count'] = len(movie.genres)
        
        # Genre features (one-hot encoding)
        for genre in available_genres:
            features_dict[f'genre_{genre}'] = 1 if genre in movie.genres else 0
        
        # Rating statistics (estimated values for new movies)
        features_dict['rating_count'] = movie.expected_rating_count
        features_dict['rating_std'] = 0.8  # Default standard deviation
        features_dict['max_rating'] = 5.0
        features_dict['min_rating'] = 1.0
        
        # Additional engineered features (with defaults)
        features_dict['rating_range'] = 4.0
        features_dict['rating_cv'] = 0.2
        features_dict['log_rating_count'] = __import__('numpy').log1p(movie.expected_rating_count)
        features_dict['popularity_score'] = movie.expected_rating_count * 3.5
        features_dict['is_single_genre'] = 1 if len(movie.genres) == 1 else 0
        features_dict['is_multi_genre'] = 1 if len(movie.genres) > 2 else 0
        features_dict['is_classic'] = 1 if (2024 - movie.release_year) > 25 else 0
        features_dict['is_recent'] = 1 if (2024 - movie.release_year) < 5 else 0
        features_dict['decade'] = ((movie.release_year // 10) * 10)
        
        # Make prediction
        predicted_rating = predictor.predict(features_dict)
        
        # Prepare confidence information
        confidence_info = {
            "model_performance": {
                "test_rmse": model_info.get('test_rmse'),
                "test_r2_score": model_info.get('test_r2'),
                "accuracy_within_0_5_stars": f"{model_info.get('accuracy_within_0_5_stars')}%"
            },
            "prediction_range": f"{max(0.5, predicted_rating - 0.5):.1f} - {min(5.0, predicted_rating + 0.5):.1f}",
            "confidence_level": "high" if model_info.get('test_r2', 0) > 0.6 else "moderate",
            "note": "Prediction based on genre, release year, and historical rating patterns"
        }
        
        return PredictionResponse(
            predicted_rating=predicted_rating,
            confidence_info=confidence_info,
            input_features={
                "title": movie.title,
                "release_year": movie.release_year,
                "genres": movie.genres,
                "movie_age": features_dict['movie_age'],
                "genre_count": features_dict['genre_count'],
                "expected_rating_count": movie.expected_rating_count
            }
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(movies: List[MovieFeatures]):
    """Predict ratings for multiple movies at once"""
    if predictor is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not loaded. Please ensure the model has been trained properly."
        )
    
    if len(movies) > 100:
        raise HTTPException(
            status_code=400,
            detail="Batch size too large. Maximum 100 movies per request."
        )
    
    try:
        predictions = []
        for movie in movies:
            # Reuse the single prediction logic
            result = await predict_rating(movie)
            predictions.append({
                "title": movie.title,
                "predicted_rating": result.predicted_rating,
                "genres": movie.genres,
                "release_year": movie.release_year
            })
        
        return {
            "predictions": predictions,
            "count": len(predictions),
            "batch_summary": {
                "avg_predicted_rating": sum(p["predicted_rating"] for p in predictions) / len(predictions),
                "rating_range": {
                    "min": min(p["predicted_rating"] for p in predictions),
                    "max": max(p["predicted_rating"] for p in predictions)
                }
            }
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=False,  # Disable reload in production
        log_level="info"
    )