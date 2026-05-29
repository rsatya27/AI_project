"""
app.py — Step 3: API Endpoint Server (Song Lookup Version)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

print("🔄 Loading AI assets & databases...")
model = joblib.load("genre_model.pkl")
encoder = joblib.load("label_encoder.pkl")
genre_songs = joblib.load("genre_songs.pkl")
song_lookup = joblib.load("song_lookup.pkl")  # Our new lookup dataframe
print("✅ Server components online.")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        query = data.get("song_name", "").strip().lower()

        if not query:
            return jsonify({"error": "Please enter a valid song title."}), 400

        # 1. Look up track (Try exact match first, then fallback to partial matching)
        match = song_lookup[song_lookup["track_name"].str.lower() == query]
        if match.empty:
            match = song_lookup[song_lookup["track_name"].str.contains(query, case=False, na=False)]

        if match.empty:
            return jsonify({"error": f"Could not find '{data['song_name']}' in our database file."}), 404

        # Select highest popularity entry matching that search parameter
        song_row = match.iloc[0]
        
        # 2. Extract features for model input
        features = [[
            float(song_row["danceability"]),
            float(song_row["energy"]),
            float(song_row["tempo"]),
            float(song_row["valence"]),
            float(song_row["acousticness"]),
            float(song_row["instrumentalness"]),
            float(song_row["loudness"]),
            float(song_row["speechiness"]),
        ]]

        # 3. Predict genre using trained classifier pipeline
        prediction = model.predict(features)
        top_genre = encoder.inverse_transform(prediction)[0]

        # Get top 5 likelihood breakdown breakdown values
        probs = model.predict_proba(features)[0]
        top5_idx = probs.argsort()[-5:][::-1]
        top5 = [
            {"genre": encoder.classes_[i], "probability": round(float(probs[i]) * 100, 1)}
            for i in top5_idx if probs[i] > 0.01
        ]

        return jsonify({
            "matched_title": song_row["track_name"],
            "matched_artist": song_row["artists"],
            "genre": top_genre,
            "top5": top5,
            "songs": genre_songs.get(top_genre, []),
            "features": {
                "Danceability": round(float(song_row["danceability"]), 2),
                "Energy": round(float(song_row["energy"]), 2),
                "Tempo": f"{int(song_row['tempo'])} BPM",
                "Valence": round(float(song_row["valence"]), 2),
                "Acousticness": round(float(song_row["acousticness"]), 2),
                "Loudness": f"{round(float(song_row['loudness']), 1)} dB"
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(port=5000, debug=False)