import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

class MovieRecommender:
    def __init__(self):
        self.movies_df = None
        self.similarity_matrix = None
        self.vectorizer = None
        self.model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
        
        # Create models directory if it doesn't exist
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
    
    def fit(self, processed_df):
        """
        Fit the recommendation model using processed dataframe
        
        Args:
            processed_df: Dataframe with processed tags
            
        Returns:
            self
        """
        self.movies_df = processed_df
        
        # Create a CountVectorizer
        self.vectorizer = CountVectorizer(max_features=5000, stop_words='english')
        
        # Create vectors from tags
        vectors = self.vectorizer.fit_transform(processed_df['tags']).toarray()
        
        # Calculate cosine similarity
        self.similarity_matrix = cosine_similarity(vectors)
        
        return self
    
    def recommend(self, movie_title, num_recommendations=5):
        """
        Get movie recommendations based on similarity
        
        Args:
            movie_title: Title of the movie to get recommendations for
            num_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended movie titles
        """
        if self.movies_df is None or self.similarity_matrix is None:
            raise Exception("Model not fitted. Call fit() first.")
        
        # Find the movie index
        try:
            movie_index = self.movies_df[self.movies_df['title'] == movie_title].index[0]
        except (IndexError, KeyError):
            return []
        
        # Get similarity scores
        similarity_scores = list(enumerate(self.similarity_matrix[movie_index]))
        
        # Sort by similarity
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N similar movies (excluding the movie itself)
        similarity_scores = similarity_scores[1:num_recommendations+1]
        
        # Get movie indices
        movie_indices = [i[0] for i in similarity_scores]
        
        # Return recommended movie titles
        return self.movies_df.iloc[movie_indices]['title'].tolist()
    
    def save_model(self, filename='recommender_model.joblib'):
        """
        Save the trained model to disk
        
        Args:
            filename: Name of the file to save the model
            
        Returns:
            Path to the saved model
        """
        if self.movies_df is None or self.similarity_matrix is None:
            raise Exception("Model not fitted. Call fit() first.")
        
        model_path = os.path.join(self.model_dir, filename)
        
        # Save model components
        model_data = {
            'movies_df': self.movies_df,
            'similarity_matrix': self.similarity_matrix,
            'vectorizer': self.vectorizer
        }
        
        joblib.dump(model_data, model_path)
        
        return model_path
    
    def load_model(self, filename='recommender_model.joblib'):
        """
        Load a trained model from disk
        
        Args:
            filename: Name of the file to load the model from
            
        Returns:
            self
        """
        model_path = os.path.join(self.model_dir, filename)
        
        try:
            model_data = joblib.load(model_path)
            
            self.movies_df = model_data['movies_df']
            self.similarity_matrix = model_data['similarity_matrix']
            self.vectorizer = model_data['vectorizer']
            
            return self
        except Exception as e:
            raise Exception(f"Error loading model: {str(e)}")