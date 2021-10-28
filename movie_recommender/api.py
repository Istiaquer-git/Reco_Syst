from flask import Flask, request, jsonify
import os
import sys
from movie_recommender.data_loader import load_data, merge_data
from movie_recommender.preprocessor import clean_data, extract_features, preprocess_for_vectorization
from movie_recommender.recommender import MovieRecommender

app = Flask(__name__)

# Initialize the recommender
recommender = MovieRecommender()

# Check if model exists, otherwise train it
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'recommender_model.joblib')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy"}), 200

@app.route('/api/movies', methods=['GET'])
def get_movies():
    """Get list of available movies"""
    if recommender.movies_df is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    # Return list of movie titles
    movies = recommender.movies_df['title'].tolist()
    return jsonify({"movies": movies}), 200

@app.route('/api/recommend', methods=['GET'])
def get_recommendations():
    """Get movie recommendations"""
    movie_title = request.args.get('movie')
    count = request.args.get('count', default=5, type=int)
    
    if not movie_title:
        return jsonify({"error": "Movie title is required"}), 400
    
    if recommender.movies_df is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        recommendations = recommender.recommend(movie_title, count)
        if not recommendations:
            return jsonify({"error": f"Movie '{movie_title}' not found"}), 404
        
        return jsonify({
            "movie": movie_title,
            "recommendations": recommendations
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def load_or_train_model():
    """Load existing model or train a new one"""
    try:
        # Try to load existing model
        if os.path.exists(model_path):
            print("Loading existing model...")
            recommender.load_model()
            return True
        
        # Train new model
        print("Training new model...")
        movies_df, credits_df = load_data()
        merged_df = merge_data(movies_df, credits_df)
        cleaned_df = clean_data(merged_df)
        features_df = extract_features(cleaned_df)
        processed_df = preprocess_for_vectorization(features_df)
        
        # Fit and save model
        recommender.fit(processed_df)
        recommender.save_model()
        
        return True
    except Exception as e:
        print(f"Error loading/training model: {str(e)}")
        return False

def start_api(host='0.0.0.0', port=5000, debug=False):
    """Start the Flask API server"""
    # Load or train the model
    if not load_or_train_model():
        print("Failed to load or train model. Exiting.")
        sys.exit(1)
    
    # Start the Flask server
    app.run(host=host, port=port, debug=debug)

if __name__ == '__main__':
    start_api(debug=True)