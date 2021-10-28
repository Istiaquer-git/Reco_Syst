import os
import sys
import unittest
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from movie_recommender.data_loader import load_data, merge_data
from movie_recommender.preprocessor import clean_data, extract_features, preprocess_for_vectorization
from movie_recommender.recommender import MovieRecommender

class TestRecommender(unittest.TestCase):
    """Test cases for the movie recommendation system"""
    
    def setUp(self):
        """Set up test data"""
        # Create a small test dataframe
        self.test_movies = pd.DataFrame({
            'id': [1, 2, 3],
            'title': ['Test Movie 1', 'Test Movie 2', 'Test Movie 3'],
            'tags': ['action adventure', 'comedy romance', 'thriller mystery']
        })
        
        # Initialize recommender
        self.recommender = MovieRecommender()
    
    def test_recommender_fit(self):
        """Test fitting the recommender model"""
        self.recommender.fit(self.test_movies)
        
        # Check if model components are created
        self.assertIsNotNone(self.recommender.movies_df)
        self.assertIsNotNone(self.recommender.similarity_matrix)
        self.assertIsNotNone(self.recommender.vectorizer)
        
        # Check dimensions
        self.assertEqual(self.recommender.similarity_matrix.shape, (3, 3))
    
    def test_recommender_recommend(self):
        """Test recommendation functionality"""
        self.recommender.fit(self.test_movies)
        
        # Get recommendations for Test Movie 1
        recommendations = self.recommender.recommend('Test Movie 1', 2)
        
        # Check if we get the expected number of recommendations
        self.assertEqual(len(recommendations), 2)
        
        # Check that the original movie is not in recommendations
        self.assertNotIn('Test Movie 1', recommendations)
    
    def test_recommender_save_load(self):
        """Test saving and loading the model"""
        # Fit the model
        self.recommender.fit(self.test_movies)
        
        # Save the model
        model_path = self.recommender.save_model('test_model.joblib')
        
        # Create a new recommender
        new_recommender = MovieRecommender()
        
        # Load the model
        new_recommender.load_model('test_model.joblib')
        
        # Check if model components are loaded
        self.assertIsNotNone(new_recommender.movies_df)
        self.assertIsNotNone(new_recommender.similarity_matrix)
        self.assertIsNotNone(new_recommender.vectorizer)
        
        # Clean up
        if os.path.exists(model_path):
            os.remove(model_path)

if __name__ == '__main__':
    unittest.main()