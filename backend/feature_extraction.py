import pandas as pd
import numpy as np
import re
from datetime import datetime
from sklearn.preprocessing import MultiLabelBinarizer
from collections import Counter

class MovieFeatureExtractor:
    def __init__(self):
        self.genre_encoder = MultiLabelBinarizer()
        self.current_year = datetime.now().year
        self.popular_tags = []
        
    def extract_year_from_title(self, title):
        """Extract year from movie title like 'Toy Story (1995)'"""
        match = re.search(r'\((\d{4})\)', title)
        return int(match.group(1)) if match else None
    
    def process_genres(self, movies_df):
        """Convert pipe-separated genres to one-hot encoded features"""
        # Split genres and handle missing values
        genre_lists = movies_df['genres'].fillna('(no genres listed)').str.split('|')
        
        # Fit and transform genres
        genre_matrix = self.genre_encoder.fit_transform(genre_lists)
        genre_columns = [f"genre_{genre}" for genre in self.genre_encoder.classes_]
        
        return pd.DataFrame(genre_matrix, columns=genre_columns, index=movies_df.index)
    
    def extract_movie_features(self, movies_df):
        """Extract basic movie features from movies.csv"""
        features_df = movies_df.copy()
        
        # Extract year from title
        features_df['release_year'] = features_df['title'].apply(self.extract_year_from_title)
        
        # Calculate movie age
        features_df['movie_age'] = self.current_year - features_df['release_year']
        features_df['movie_age'] = features_df['movie_age'].fillna(features_df['movie_age'].median())
        
        # Count number of genres per movie
        features_df['genre_count'] = features_df['genres'].str.count('\|') + 1
        features_df['genre_count'] = features_df['genre_count'].fillna(1)
        
        # Process genres into one-hot encoded features
        genre_features = self.process_genres(movies_df)
        
        # Combine features
        result_df = pd.concat([
            features_df[['movieId', 'title', 'release_year', 'movie_age', 'genre_count']],
            genre_features
        ], axis=1)
        
        return result_df
    
    def extract_rating_features(self, ratings_df):
        """Extract aggregated rating features per movie"""
        rating_stats = ratings_df.groupby('movieId').agg({
            'rating': ['mean', 'std', 'count', 'min', 'max']
        }).round(3)
        
        # Flatten column names
        rating_stats.columns = ['avg_rating', 'rating_std', 'rating_count', 'min_rating', 'max_rating']
        rating_stats = rating_stats.fillna(0)
        rating_stats = rating_stats.reset_index()
        
        return rating_stats
    
    def extract_tag_features(self, tags_df, top_n_tags=20):
        """Extract popular tags as features"""
        if tags_df.empty:
            return pd.DataFrame(columns=['movieId'])
            
        # Get most popular tags across all movies
        all_tags = tags_df['tag'].str.lower().str.strip()
        tag_counts = Counter(all_tags)
        self.popular_tags = [tag for tag, count in tag_counts.most_common(top_n_tags)]
        
        # Create binary features for popular tags per movie
        tag_features = []
        
        for movie_id in tags_df['movieId'].unique():
            movie_tags = tags_df[tags_df['movieId'] == movie_id]['tag'].str.lower().str.strip()
            movie_tag_features = {'movieId': movie_id}
            
            for tag in self.popular_tags:
                movie_tag_features[f'tag_{tag}'] = int(tag in movie_tags.values)
            
            tag_features.append(movie_tag_features)
        
        return pd.DataFrame(tag_features)
    
    def create_feature_matrix(self, movies_df, ratings_df, tags_df):
        """Create complete feature matrix for ML model"""
        print("Extracting movie features...")
        movie_features = self.extract_movie_features(movies_df)
        
        print("Extracting rating features...")
        rating_features = self.extract_rating_features(ratings_df)
        
        print("Extracting tag features...")
        tag_features = self.extract_tag_features(tags_df)
        
        # Merge all features
        print("Merging features...")
        final_df = movie_features.merge(rating_features, on='movieId', how='left')
        
        if not tag_features.empty:
            final_df = final_df.merge(tag_features, on='movieId', how='left')
            # Fill missing tag features with 0
            tag_columns = [col for col in final_df.columns if col.startswith('tag_')]
            final_df[tag_columns] = final_df[tag_columns].fillna(0)
        
        # Handle missing values
        final_df['rating_std'] = final_df['rating_std'].fillna(0)
        final_df = final_df.fillna(final_df.median(numeric_only=True))
        
        print(f"Final feature matrix shape: {final_df.shape}")
        print(f"Features: {[col for col in final_df.columns if col not in ['movieId', 'title', 'avg_rating']]}")
        
        return final_df
    
    def get_feature_columns(self, df):
        """Get list of feature columns (excluding target and metadata)"""
        exclude_cols = ['movieId', 'title', 'avg_rating']
        return [col for col in df.columns if col not in exclude_cols]
    
def load_data():
    return {
        'movies': pd.read_csv("ml-32m/movies.csv"),
        'ratings': pd.read_csv("ml-32m/ratings.csv"),
        'tags': pd.read_csv("ml-32m/tags.csv")
    }

if __name__ == "__main__":
    
    # Load data
    data = load_data()
    
    # Extract features
    extractor = MovieFeatureExtractor()
    feature_matrix = extractor.create_feature_matrix(
        data['movies'], 
        data['ratings'], 
        data['tags']
    )
    
    print("\n=== Feature Matrix Sample ===")
    print(feature_matrix.head())
    print(f"\nTarget variable (avg_rating) stats:")
    print(feature_matrix['avg_rating'].describe())