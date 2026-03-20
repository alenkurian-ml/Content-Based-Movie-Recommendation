from flask import Flask, request, jsonify, render_template
import threading
from recommender import MovieRecommender

app = Flask(__name__)

# Global variables for the recommender state
recommender = None
is_loading = True
error_msg = None

def load_data():
    global recommender, is_loading, error_msg
    try:
        recommender = MovieRecommender()
        if not recommender.is_ready:
            error_msg = "Please ensure both 'data/tmdb_5000_movies.csv' and 'data/tmdb_5000_credits.csv' exist."
    except Exception as e:
        error_msg = f"Failed to load recommender: {str(e)}"
    finally:
        is_loading = False

# Load data asynchronously to keep the server responsive
threading.Thread(target=load_data).start()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/status')
def status():
    return jsonify({
        "ready": not is_loading and recommender and recommender.is_ready,
        "loading": is_loading,
        "error": error_msg
    })

@app.route('/api/recommend')
def recommend():
    movie = request.args.get('movie')
    
    if not movie:
        return jsonify({"error": "No movie parameter provided"}), 400
        
    if is_loading:
        return jsonify({"error": "System is still loading the datasets"}), 503
        
    if not recommender or not recommender.is_ready:
        return jsonify({"error": "Recommender system is not available. Check datasets."}), 503
        
    try:
        recs = recommender.get_recommendations(movie)
        if recs is None:
            return jsonify({"error": f"Movie '{movie}' not found in the dataset"}), 404
        return jsonify(recs)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Starting Flask server on http://localhost:5000")
    app.run(debug=True, port=5000, use_reloader=False)