#!/usr/bin/env python3
"""
Movie Recommendation System
Main entry point for running the recommendation system
"""
import argparse
import os
import sys
from movie_recommender.data_loader import load_data, merge_data
from movie_recommender.preprocessor import clean_data, extract_features, preprocess_for_vectorization
from movie_recommender.recommender import MovieRecommender
from movie_recommender.api import start_api

def train_model():
    """Train and save the recommendation model"""
    print("Loading data...")
    movies_df, credits_df = load_data()
    
    print("Merging datasets...")
    merged_df = merge_data(movies_df, credits_df)
    
    print("Cleaning data...")
    cleaned_df = clean_data(merged_df)
    
    print("Extracting features...")
    features_df = extract_features(cleaned_df)
    
    print("Preprocessing for vectorization...")
    processed_df = preprocess_for_vectorization(features_df)
    
    print("Training model...")
    recommender = MovieRecommender()
    recommender.fit(processed_df)
    
    model_path = recommender.save_model()
    print(f"Model saved to {model_path}")

def recommend_movies(movie_title, count=5):
    """Get movie recommendations for a given title"""
    recommender = MovieRecommender()
    
    try:
        recommender.load_model()
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print("Training a new model...")
        train_model()
        recommender.load_model()
    
    recommendations = recommender.recommend(movie_title, count)
    
    if not recommendations:
        print(f"Movie '{movie_title}' not found or no recommendations available.")
        return
    
    print(f"\nRecommendations for '{movie_title}':")
    for i, movie in enumerate(recommendations, 1):
        print(f"{i}. {movie}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Movie Recommendation System")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the recommendation model")
    
    # Recommend command
    recommend_parser = subparsers.add_parser("recommend", help="Get movie recommendations")
    recommend_parser.add_argument("movie", help="Movie title to get recommendations for")
    recommend_parser.add_argument("--count", "-c", type=int, default=5, help="Number of recommendations to return")
    
    # API command
    api_parser = subparsers.add_parser("api", help="Start the API server")
    api_parser.add_argument("--host", default="0.0.0.0", help="Host to bind the server to")
    api_parser.add_argument("--port", "-p", type=int, default=5000, help="Port to bind the server to")
    api_parser.add_argument("--debug", action="store_true", help="Run in debug mode")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train_model()
    elif args.command == "recommend":
        recommend_movies(args.movie, args.count)
    elif args.command == "api":
        start_api(args.host, args.port, args.debug)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()