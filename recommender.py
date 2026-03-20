import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

class MovieRecommender:
    def __init__(self, movies_path='data/tmdb_5000_movies.csv', credits_path='data/tmdb_5000_credits.csv'):
        """Initialize the recommender system with TMDB dataset"""
        self.movies_path = movies_path
        self.credits_path = credits_path
        self.similarity_matrix = None
        self.movies_list = pd.DataFrame()
        self.is_ready = False
        self._prepare_data()
    
    def _prepare_data(self):
        """Prepare and process TMDB movie data"""
        if not os.path.exists(self.movies_path) or not os.path.exists(self.credits_path):
            print(f"Error: Datasets not found at {self.movies_path} or {self.credits_path}")
            return
            
        try:
            movies = pd.read_csv(self.movies_path)
            credits = pd.read_csv(self.credits_path)
            
            # TMDB credits has 'movie_id' and 'title', movies has 'id' and 'title'
            # We merge on title to combine the features
            movies = movies.merge(credits, on='title')
            
            # Keep necessary columns
            features = ['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']
            movies = movies[features]
            
            # Drop rows with missing overview/etc if any
            movies.dropna(inplace=True)
            
            # Parse JSON string columns using ast.literal_eval
            def convert(text):
                try:
                    return [i['name'] for i in ast.literal_eval(text)]
                except:
                    return []

            def convert3(text):
                try:
                    L = [i['name'] for i in ast.literal_eval(text)]
                    return L[:3]  # Only top 3 actors
                except:
                    return []

            def fetch_director(text):
                try:
                    for i in ast.literal_eval(text):
                        if i['job'] == 'Director':
                            return [i['name']]
                    return []
                except:
                    return []
            
            # Apply parsers
            movies['genres'] = movies['genres'].apply(convert)
            movies['keywords'] = movies['keywords'].apply(convert)
            movies['cast'] = movies['cast'].apply(convert3)
            movies['crew'] = movies['crew'].apply(fetch_director)
            
            # Convert overview to list of words
            movies['overview'] = movies['overview'].apply(lambda x: x.split() if isinstance(x, str) else [])
            
            # Remove spaces in names/keywords to create specific tags (e.g., 'Science Fiction' -> 'ScienceFiction')
            for col in ['genres', 'keywords', 'cast', 'crew']:
                movies[col] = movies[col].apply(lambda x: [i.replace(" ", "") for i in x])
                
            # Combine all features into single 'tags' string
            movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
            movies['tags'] = movies['tags'].apply(lambda x: " ".join(x).lower())
            
            # Keep only needed columns for recommendation memory
            self.movies_list = movies[['movie_id', 'title', 'tags']].copy()
            self.movies_list.reset_index(drop=True, inplace=True)
            
            # Create TF-IDF vectors
            # Restrict max_features to 5000 to save memory and processing time
            tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
            tfidf_matrix = tfidf.fit_transform(self.movies_list['tags'])
            
            # Calculate cosine similarity matrix
            self.similarity_matrix = cosine_similarity(tfidf_matrix)
            self.is_ready = True
            
        except Exception as e:
            print(f"Error processing data: {e}")
            self.is_ready = False
            
    def get_recommendations(self, movie_title, top_n=5):
        """Get movie recommendations by Title"""
        if not self.is_ready:
            return None
            
        try:
            movie_title_lower = movie_title.lower().strip()
            
            # 1. Try exact match
            match = self.movies_list[self.movies_list['title'].str.lower() == movie_title_lower]
            
            # 2. Try partial match if exact fails
            if match.empty:
                match = self.movies_list[self.movies_list['title'].str.lower().str.contains(movie_title_lower, na=False)]
                
                # Still empty? Target not found
                if match.empty:
                    return None
                    
            # Get the index of the best match
            movie_idx = match.index[0]
            
            # Compute similarities from the pre-calculated matrix
            similarity_scores = list(enumerate(self.similarity_matrix[movie_idx]))
            
            # Sort by highest similarity
            similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
            
            # Top N similar movies (index 0 is the movie itself, so slice from 1)
            top_movies = similarity_scores[1:top_n+1]
            
            recommendations = []
            for idx, score in top_movies:
                recommendations.append({
                    'title': self.movies_list.iloc[idx]['title'],
                    'similarity': round(score * 100, 2)
                })
            
            return recommendations
        except Exception as e:
            print(f"Error getting recommendations: {e}")
            return None