import pandas as pd
import numpy as np
import ast
from nltk.stem.porter import PorterStemmer
import re

ps = PorterStemmer()

def clean_data(df):
    """
    Clean and prepare the merged dataframe for feature extraction
    
    Args:
        df: Merged dataframe with movies and credits data
        
    Returns:
        Cleaned dataframe with selected columns
    """
    # Select relevant columns
    df = df[['id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    
    # Drop rows with missing values
    df.dropna(inplace=True)
    
    return df

def extract_features(df):
    """
    Extract and process features from the dataframe
    
    Args:
        df: Cleaned dataframe
        
    Returns:
        Dataframe with processed features
    """
    # Convert string representations to Python objects
    df['genres'] = df['genres'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)])
    df['keywords'] = df['keywords'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)])
    
    # Extract top 3 cast members
    df['cast'] = df['cast'].apply(lambda x: [i['name'] for i in ast.literal_eval(x)][:3])
    
    # Extract director from crew
    df['crew'] = df['crew'].apply(get_director)
    
    # Convert lists to space-separated strings
    df['genres'] = df['genres'].apply(lambda x: ' '.join(x).lower())
    df['keywords'] = df['keywords'].apply(lambda x: ' '.join(x).lower())
    df['cast'] = df['cast'].apply(lambda x: ' '.join(x).lower())
    df['crew'] = df['crew'].apply(lambda x: ' '.join(x).lower())
    
    # Clean overview text
    df['overview'] = df['overview'].apply(lambda x: x.lower())
    
    # Combine all features into a single 'tags' column
    df['tags'] = df['overview'] + ' ' + df['genres'] + ' ' + df['keywords'] + ' ' + df['cast'] + ' ' + df['crew']
    
    # Select only necessary columns for the final dataframe
    final_df = df[['id', 'title', 'tags']]
    
    return final_df

def get_director(crew_list):
    """
    Extract director name from crew list
    
    Args:
        crew_list: String representation of crew list
        
    Returns:
        List containing director name or empty list
    """
    crew = ast.literal_eval(crew_list)
    directors = [i['name'] for i in crew if i['job'] == 'Director']
    return directors if directors else []

def stem_text(text):
    """
    Apply stemming to text
    
    Args:
        text: Input text
        
    Returns:
        Stemmed text
    """
    y = []
    for word in text.split():
        y.append(ps.stem(word))
    return " ".join(y)

def preprocess_for_vectorization(df):
    """
    Apply final preprocessing steps before vectorization
    
    Args:
        df: Dataframe with combined tags
        
    Returns:
        Dataframe with stemmed tags
    """
    # Apply stemming to tags
    df['tags'] = df['tags'].apply(stem_text)
    
    # Remove special characters
    df['tags'] = df['tags'].apply(lambda x: re.sub(r'[^\w\s]', '', x))
    
    return df