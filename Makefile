.PHONY: setup train test api clean lint

# Default target
all: setup train test

# Setup environment
setup:
	pip install -r requirements.txt
	python -c "import nltk; nltk.download('punkt')"

# Train the model
train:
	python main.py train

# Run tests
test:
	pytest tests/

# Start the API server
api:
	python main.py api

# Clean generated files
clean:
	rm -rf models/*.joblib
	rm -rf __pycache__/
	rm -rf movie_recommender/__pycache__/
	rm -rf tests/__pycache__/
	rm -rf .pytest_cache/

# Run linting
lint:
	pylint movie_recommender/ tests/ main.py