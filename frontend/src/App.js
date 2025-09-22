import React, { useState, useEffect } from 'react';
import {
  Container,
  Paper,
  Typography,
  TextField,
  Button,
  Box,
  Grid,
  Chip,
  Slider,
  Card,
  CardContent,
  Alert,
  CircularProgress,
  Rating,
  AppBar,
  Toolbar,
  Divider,
  Stack,
  LinearProgress
} from '@mui/material';
import {
  MovieCreation,
  TrendingUp,
  CheckCircle,
  Error,
  Assessment,
  Star
} from '@mui/icons-material';
import { createTheme, ThemeProvider } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';

const theme = createTheme({
  palette: {
    primary: {
      main: '#1976d2',
    },
    secondary: {
      main: '#dc004e',
    },
    background: {
      default: '#f5f5f5',
    },
  },
  typography: {
    h4: {
      fontWeight: 600,
    },
    h6: {
      fontWeight: 600,
    },
  },
});

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function App() {
  const [movieData, setMovieData] = useState({
    title: '',
    release_year: new Date().getFullYear(),
    genres: [],
    expected_rating_count: 100
  });

  const [availableGenres, setAvailableGenres] = useState([]);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  const apiCall = async (endpoint, options = {}) => {
    const url = `${API_BASE_URL}${endpoint}`;
    const config = {
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
      ...options,
    };

    try {
      const response = await fetch(url, config);
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
        throw new Error(errorData.detail || `HTTP ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('API call failed:', error);
      throw error;
    }
  };

  useEffect(() => {
    const fetchInitialData = async () => {
      try {
        const [genresResponse, modelResponse] = await Promise.all([
          apiCall('/genres'),
          apiCall('/model/info')
        ]);
        
        setAvailableGenres(genresResponse.genres || []);
        setModelInfo(modelResponse);
      } catch (error) {
        console.error('Failed to fetch initial data:', error);
        setError('Failed to connect to the backend. Make sure the API is running.');
      }
    };

    fetchInitialData();
  }, []);

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setMovieData(prev => ({
      ...prev,
      [name]: name === 'release_year' || name === 'expected_rating_count' ? parseInt(value) : value
    }));
  };

  const handleSliderChange = (event, newValue) => {
    setMovieData(prev => ({
      ...prev,
      expected_rating_count: newValue
    }));
  };

  const handleGenreToggle = (genre) => {
    setMovieData(prev => ({
      ...prev,
      genres: prev.genres.includes(genre)
        ? prev.genres.filter(g => g !== genre)
        : [...prev.genres, genre]
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const response = await apiCall('/predict', {
        method: 'POST',
        body: JSON.stringify(movieData)
      });
      setPrediction(response);
    } catch (error) {
      console.error('Prediction failed:', error);
      setError(error.message || 'Failed to get prediction. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  const getPredictionColor = (rating) => {
    if (rating >= 4.5) return 'success';
    if (rating >= 4.0) return 'info';
    if (rating >= 3.5) return 'warning';
    if (rating >= 3.0) return 'primary';
    return 'error';
  };

  const getPredictionLabel = (rating) => {
    if (rating >= 4.5) return 'Outstanding';
    if (rating >= 4.0) return 'Excellent';
    if (rating >= 3.5) return 'Good';
    if (rating >= 3.0) return 'Average';
    return 'Below Average';
  };

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      
      {/* Header */}
      <AppBar position="static" elevation={1}>
        <Toolbar>
          <MovieCreation sx={{ mr: 2 }} />
          <Box sx={{ flexGrow: 1 }}>
            <Typography variant="h6" component="div">
              CineScore AI
            </Typography>
            <Typography variant="body2" sx={{ opacity: 0.8 }}>
              Advanced Movie Rating Predictions
            </Typography>
          </Box>
          {modelInfo && (
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Box 
                  sx={{ 
                    width: 8, 
                    height: 8, 
                    borderRadius: '50%', 
                    bgcolor: 'success.main',
                    animation: 'pulse 2s infinite'
                  }} 
                />
                <Typography variant="body2">Model Active</Typography>
              </Box>
              {modelInfo.model_performance && (
                <Typography variant="body2">
                  Accuracy: {modelInfo.model_performance.accuracy_within_0_5_stars}%
                </Typography>
              )}
            </Box>
          )}
        </Toolbar>
      </AppBar>

      {/* Main Content */}
      <Container maxWidth="lg" sx={{ p: 4 }}>
        <Grid container spacing={4} justifyContent="center">
          
          {/* Input Form */}
          <Grid item xs={12} md={6} lg={5} sx={{m:4}}>
            <Paper 
              elevation={3} 
              sx={{ 
                p: 6,
                borderRadius: 3,
                height: 'fit-content',
                position: 'sticky',
                top: 24
              }}
            >
              <Box sx={{ display: 'flex', alignItems: 'center', mb: 3 }}>
                <Assessment sx={{ mr: 2, color: 'primary.main' }} />
                <Typography variant="h6" component="h2">
                  Movie Details
                </Typography>
              </Box>

              <Box component="form" onSubmit={handleSubmit}>
                <Stack spacing={3}>
                  {/* Movie Title */}
                  <TextField
                    fullWidth
                    label="Movie Title"
                    name="title"
                    value={movieData.title}
                    onChange={handleInputChange}
                    placeholder="Enter movie title..."
                    required
                    variant="outlined"
                  />

                  {/* Release Year */}
                  <TextField
                    fullWidth
                    label="Release Year"
                    name="release_year"
                    type="number"
                    value={movieData.release_year}
                    onChange={handleInputChange}
                    inputProps={{ min: 1900, max: new Date().getFullYear() + 5 }}
                    required
                    variant="outlined"
                  />

                  {/* Expected Popularity Slider */}
                  <Box>
                    <Typography gutterBottom>
                      Expected Popularity: {movieData.expected_rating_count.toLocaleString()} ratings
                    </Typography>
                    <Slider
                      value={movieData.expected_rating_count}
                      onChange={handleSliderChange}
                      min={1}
                      max={5000}
                      valueLabelDisplay="auto"
                      valueLabelFormat={(value) => value.toLocaleString()}
                      marks={[
                        { value: 1, label: 'Niche' },
                        { value: 2500, label: 'Popular' },
                        { value: 5000, label: 'Blockbuster' }
                      ]}
                    />
                  </Box>

                  {/* Genres */}
                  <Box>
                    <Typography variant="subtitle1" gutterBottom>
                      Movie Genres ({movieData.genres.length} selected)
                    </Typography>
                    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 1, mt: 1 }}>
                      {availableGenres.map((genre) => (
                        <Chip
                          key={genre}
                          label={genre}
                          onClick={() => handleGenreToggle(genre)}
                          color={movieData.genres.includes(genre) ? 'primary' : 'default'}
                          variant={movieData.genres.includes(genre) ? 'filled' : 'outlined'}
                          clickable
                        />
                      ))}
                    </Box>
                    {movieData.genres.length === 0 && (
                      <Alert severity="warning" sx={{ mt: 2 }}>
                        Please select at least one genre
                      </Alert>
                    )}
                  </Box>

                  {/* Submit Button */}
                  <Button
                    type="submit"
                    variant="contained"
                    size="large"
                    disabled={loading || movieData.genres.length === 0}
                    startIcon={loading ? <CircularProgress size={20} /> : <TrendingUp />}
                    sx={{ 
                      py: 1.5,
                      borderRadius: 2,
                      textTransform: 'none',
                      fontSize: '1.1rem'
                    }}
                  >
                    {loading ? 'Analyzing Movie...' : 'Predict Rating'}
                  </Button>
                </Stack>
              </Box>
            </Paper>
          </Grid>

          {/* Results Section */}
          <Grid item xs={12} md={6} lg={5}>
            <Stack spacing={3}>
              
              {/* Error Alert */}
              {error && (
                <Alert 
                  severity="error" 
                  icon={<Error />}
                  sx={{ borderRadius: 2 }}
                >
                  <Typography variant="subtitle2">Connection Error</Typography>
                  {error}
                </Alert>
              )}

              {/* Prediction Results */}
              {prediction && (
                <Card 
                  elevation={8}
                  sx={{ 
                    borderRadius: 3,
                    border: 2,
                    borderColor: `${getPredictionColor(prediction.predicted_rating)}.main`,
                    backgroundColor: `${getPredictionColor(prediction.predicted_rating)}.50`
                  }}
                >
                  <CardContent sx={{ p: 6, textAlign: 'center' }}>
                    <Typography variant="h6" gutterBottom>
                      Prediction Result
                    </Typography>
                    
                    <Box sx={{ mb: 3 }}>
                      <Typography 
                        variant="h2" 
                        component="div" 
                        sx={{ 
                          fontWeight: 'bold',
                          mb: 2,
                          color: `${getPredictionColor(prediction.predicted_rating)}.main`
                        }}
                      >
                        {prediction.predicted_rating.toFixed(1)}
                      </Typography>
                      
                      <Rating 
                        value={prediction.predicted_rating} 
                        precision={0.1}
                        size="large"
                        readOnly
                        sx={{ mb: 2 }}
                      />
                      
                      <Chip
                        label={getPredictionLabel(prediction.predicted_rating)}
                        color={getPredictionColor(prediction.predicted_rating)}
                        variant="filled"
                        size="large"
                        sx={{ 
                          fontSize: '1rem',
                          fontWeight: 'bold',
                          py: 1
                        }}
                      />
                    </Box>

                    <Divider sx={{ mb: 3 }} />

                    {/* Movie Summary */}
                    <Card variant="outlined" sx={{ mb: 3, textAlign: 'left' }}>
                      <CardContent>
                        <Typography variant="subtitle1" gutterBottom sx={{ fontWeight: 'bold' }}>
                          Movie Summary
                        </Typography>
                        <Grid container spacing={2}>
                          <Grid item xs={6}>
                            <Typography variant="body2" color="text.secondary">
                              Title
                            </Typography>
                            <Typography variant="body1" sx={{ fontWeight: 'medium' }}>
                              {prediction.input_features.title}
                            </Typography>
                          </Grid>
                          <Grid item xs={6}>
                            <Typography variant="body2" color="text.secondary">
                              Release Year
                            </Typography>
                            <Typography variant="body1" sx={{ fontWeight: 'medium' }}>
                              {prediction.input_features.release_year}
                            </Typography>
                          </Grid>
                          <Grid item xs={12}>
                            <Typography variant="body2" color="text.secondary">
                              Genres
                            </Typography>
                            <Box sx={{ mt: 0.5 }}>
                              {prediction.input_features.genres.map((genre) => (
                                <Chip 
                                  key={genre}
                                  label={genre} 
                                  size="small" 
                                  sx={{ mr: 0.5, mb: 0.5 }}
                                />
                              ))}
                            </Box>
                          </Grid>
                          <Grid item xs={12}>
                            <Typography variant="body2" color="text.secondary">
                              Expected Ratings
                            </Typography>
                            <Typography variant="body1" sx={{ fontWeight: 'medium' }}>
                              {prediction.input_features.expected_rating_count.toLocaleString()}
                            </Typography>
                          </Grid>
                        </Grid>
                      </CardContent>
                    </Card>

                    {/* Confidence Information */}
                    {prediction.confidence_info && (
                      <Card variant="outlined" sx={{ textAlign: 'left' }}>
                        <CardContent>
                          <Typography variant="subtitle1" gutterBottom sx={{ fontWeight: 'bold' }}>
                            Prediction Confidence
                          </Typography>
                          <Grid container spacing={2}>
                            <Grid item xs={12} sm={6}>
                              <Typography variant="body2" color="text.secondary">
                                Prediction Range
                              </Typography>
                              <Typography variant="body1" sx={{ fontWeight: 'medium' }}>
                                {prediction.confidence_info.prediction_range}
                              </Typography>
                            </Grid>
                            {prediction.confidence_info.model_performance && (
                              <Grid item xs={12} sm={6}>
                                <Typography variant="body2" color="text.secondary">
                                  Model Accuracy
                                </Typography>
                                <Typography variant="body1" sx={{ fontWeight: 'medium' }}>
                                  {prediction.confidence_info.model_performance.accuracy_within_0_5_stars}
                                </Typography>
                              </Grid>
                            )}
                          </Grid>
                        </CardContent>
                      </Card>
                    )}
                  </CardContent>
                </Card>
              )}

              {/* Model Information */}
              {modelInfo && (
                <Card elevation={4} sx={{ borderRadius: 2}}>
                  <CardContent>
                    <Box sx={{ display: 'flex', alignItems: 'center', mb: 2 }}>
                      <CheckCircle sx={{ mr: 2, color: 'success.main' }} />
                      <Typography variant="h6">
                        Model Status
                      </Typography>
                    </Box>
                    
                    <Grid container spacing={2}>
                      <Grid item xs={6} sm={3}>
                        <Typography variant="body2" color="text.secondary">
                          Status
                        </Typography>
                        <Chip 
                          label={modelInfo.status}
                          color="success"
                          size="small"
                          variant="filled"
                        />
                      </Grid>
                      {modelInfo.model_performance && (
                        <>
                          <Grid item xs={6} sm={3}>
                            <Typography variant="body2" color="text.secondary">
                              Accuracy (±0.5★)
                            </Typography>
                            <Typography variant="body1" sx={{ fontWeight: 'bold', color: 'success.main' }}>
                              {modelInfo.model_performance.accuracy_within_0_5_stars}%
                            </Typography>
                          </Grid>
                          <Grid item xs={6} sm={3}>
                            <Typography variant="body2" color="text.secondary">
                              R² Score
                            </Typography>
                            <Typography variant="body1" sx={{ fontWeight: 'bold' }}>
                              {(modelInfo.model_performance.test_r2 || 0).toFixed(3)}
                            </Typography>
                          </Grid>
                          <Grid item xs={6} sm={3}>
                            <Typography variant="body2" color="text.secondary">
                              RMSE
                            </Typography>
                            <Typography variant="body1" sx={{ fontWeight: 'bold' }}>
                              {(modelInfo.model_performance.test_rmse || 0).toFixed(3)}
                            </Typography>
                          </Grid>
                        </>
                      )}
                    </Grid>
                  </CardContent>
                </Card>
              )}
            </Stack>
          </Grid>
        </Grid>
      </Container>
    </ThemeProvider>
  );
}

export default App;