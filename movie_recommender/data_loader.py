import pandas as pd
import os

def load_data(movies_path=None, credits_path=None):
    """
    Load movie and credits data from CSV files
    
    Args:
        movies_path: Path to the movies CSV file
        credits_path: Path to the credits CSV file
        
    Returns:
        Tuple of (movies_df, credits_df)
    """
    # Use default paths if not provided
    if movies_path is None:
        movies_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tmdb_5000_movies.csv')
    
    if credits_path is None:
        credits_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tmdb_5000_credits.csv')
    
    # Load the data
    try:
        movies_df = pd.read_csv(movies_path)
        credits_df = pd.read_csv(credits_path)
        return movies_df, credits_df
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")

def merge_data(movies_df, credits_df):
    """
    Merge movies and credits dataframes
    
    Args:
        movies_df: Movies dataframe
        credits_df: Credits dataframe
        
    Returns:
        Merged dataframe
    """
    # Rename movie_id column to id for merging
    credits_df.rename(columns={'movie_id': 'id'}, inplace=True)
    
    # Merge the dataframes
    merged_df = movies_df.merge(credits_df, on='id')
    
    return merged_df