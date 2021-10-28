# Movies Recommendation System

[![Build Status](https://img.shields.io/github/workflow/status/username/movies-recommendation/CI)](https://github.com/username/movies-recommendation/actions)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)

## Overview

A sophisticated movie recommendation engine that leverages natural language processing and machine learning to suggest similar movies based on content features. The system analyzes movie metadata including genres, keywords, cast, and crew to create a powerful content-based recommendation algorithm. Features include a command-line interface, RESTful API, and modular architecture for easy extension and integration.

## Table of Contents

- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Installation & Setup](#installation--setup)
- [Configuration](#configuration)
- [Running the App](#running-the-app)
- [Usage](#usage)
- [Testing](#testing)
- [Linting & Formatting](#linting--formatting)
- [Build, Release & CI/CD](#build-release--cicd)
- [Deployment](#deployment)
- [Security](#security)
- [Performance & Scaling](#performance--scaling)
- [Observability](#observability)
- [Troubleshooting & FAQ](#troubleshooting--faq)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

## Repository Structure

```
├── .github/workflows/    # CI/CD pipeline configurations
├── movie_recommender/    # Core package with modular components
│   ├── __init__.py       # Package initialization
│   ├── api.py            # Flask API implementation
│   ├── data_loader.py    # Data loading and preprocessing utilities
│   ├── preprocessor.py   # Text preprocessing and feature extraction
│   └── recommender.py    # Recommendation engine implementation
├── tests/                # Test suite
├── Makefile              # Build automation
├── main.py               # CLI entry point
├── requirements.txt      # Project dependencies
└── *.csv                 # Dataset files
```

## Tech Stack

- **Language**: Python 3.8+
- **Machine Learning**: scikit-learn, NLTK
- **Data Processing**: NumPy, Pandas
- **API Framework**: Flask
- **Visualization**: Matplotlib, Seaborn
- **Development**: Jupyter Notebook
- **Testing**: pytest
- **CI/CD**: GitHub Actions

## Quick Start

The fastest way to get started with the Movies Recommendation System:

```bash
# Clone the repository
git clone https://github.com/username/movies-recommendation.git
cd movies-recommendation

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"

# Train the model
python main.py train

# Get recommendations
python main.py recommend "The Dark Knight"

# Start the API server
python main.py api
```

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM recommended for model training

### Installation Steps

```bash
# Create and activate a virtual environment (recommended)
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data
python -c "import nltk; nltk.download('punkt')"
```

### Dataset Setup

The system requires two CSV files from TMDB (The Movie Database):
- `tmdb_5000_movies.csv`: Contains movie metadata
- `tmdb_5000_credits.csv`: Contains cast and crew information

Place these files in the project root directory.

## Configuration

The application uses command-line arguments for configuration. No environment variables are required.

| Parameter | Type | Default | Required | Description |
|-----------|------|---------|----------|-------------|
| `--host`  | string | 0.0.0.0 | No | Host address for the API server |
| `--port`  | integer | 5000 | No | Port for the API server |
| `--debug` | boolean | False | No | Enable debug mode for the API server |
| `--count` | integer | 5 | No | Number of recommendations to return |

## Running the App

### Development Mode

```bash
# Start the API server in debug mode
python main.py api --debug

# Or use the Makefile
make api
```

### Production Mode

```bash
# Start the API server
python main.py api --host 0.0.0.0 --port 5000
```

## Usage

### CLI Interface

The application provides a command-line interface with the following commands:

**Train the recommendation model:**
```bash
python main.py train
```

**Get movie recommendations:**
```bash
python main.py recommend "The Dark Knight"
python main.py recommend "Avatar" --count 10
```

**Start the API server:**
```bash
python main.py api [--host HOST] [--port PORT] [--debug]
```

### API Endpoints

The system provides a RESTful API with the following endpoints:

**Health Check:**
```
GET /health
```

Example response:
```json
{
  "status": "ok",
  "version": "1.0.0"
}
```

**List Available Movies:**
```
GET /movies
```

Example response:
```json
{
  "count": 4803,
  "movies": ["Avatar", "Titanic", "The Avengers", "..."]
}
```

**Get Recommendations:**
```
GET /recommendations?movie=The%20Dark%20Knight&count=5
```

Example response:
```json
{
  "movie": "The Dark Knight",
  "recommendations": [
    "Batman Begins",
    "The Dark Knight Rises",
    "Batman",
    "Batman Returns",
    "Batman Forever"
  ]
}
```

## Testing

Run the test suite using pytest:

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=movie_recommender

# Or use the Makefile
make test
```

The test suite includes unit tests for the recommendation engine, ensuring that the model training, recommendation, and model persistence functions work correctly.

## Linting & Formatting

The project uses pylint for code quality checks:

```bash
# Run linting
pylint movie_recommender main.py tests

# Or use the Makefile
make lint
```

## Build, Release & CI/CD

### CI Pipeline

The project uses GitHub Actions for continuous integration. The workflow is defined in `.github/workflows/ci.yml` and includes:

1. Setting up Python environment
2. Installing dependencies
3. Running tests
4. Linting code

### Building for Production

```bash
# Train the model before deployment
python main.py train

# Package the application (if needed)
pip install build
python -m build
```

## Deployment

### Docker Deployment

A Dockerfile is not currently included but could be created with:

```dockerfile
FROM python:3.8-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import nltk; nltk.download('punkt')"

COPY . .

# Train the model
RUN python main.py train

EXPOSE 5000

CMD ["python", "main.py", "api", "--host", "0.0.0.0", "--port", "5000"]
```

### Health Checks

The API provides a health endpoint at `/health` that can be used for container health checks.

## Security

- The application does not currently implement authentication or authorization
- No sensitive data is processed or stored
- API rate limiting is not implemented

### Security Checklist

- [ ] Implement API authentication
- [ ] Add rate limiting
- [ ] Set up HTTPS for production deployment
- [ ] Implement input validation for API endpoints

## Performance & Scaling

- The recommendation model uses cosine similarity which scales with the number of movies
- Model training is performed once and the model is persisted to disk
- For large datasets, consider implementing pagination for the `/movies` endpoint
- The current implementation is suitable for datasets with thousands of movies

## Observability

The application uses Python's built-in logging module. Log levels can be controlled via the `--debug` flag when starting the API server.

## Troubleshooting & FAQ

### Common Issues

1. **Model not found error**
   - Solution: Run `python main.py train` to generate the model

2. **Movie not found in recommendations**
   - Solution: Check spelling and case of the movie title

3. **NLTK data missing**
   - Solution: Run `python -c "import nltk; nltk.download('punkt')"`

4. **High memory usage during training**
   - Solution: Reduce the dataset size or use a machine with more RAM

5. **Slow recommendation generation**
   - Solution: The first recommendation request may be slow as it loads the model

## Roadmap

- Add user-based collaborative filtering
- Implement a web interface
- Add support for personalized recommendations
- Integrate with external movie APIs for additional metadata
- Implement caching for frequently requested recommendations

## Acknowledgements

- [TMDB](https://www.themoviedb.org/) for providing the movie dataset
- scikit-learn for machine learning algorithms
- NLTK for natural language processing capabilities
- Flask for the API framework
