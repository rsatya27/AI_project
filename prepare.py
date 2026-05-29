"""
prepare.py — Step 1: Clean and prepare data (Song Lookup Version)
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os

print("📂 Loading dataset...")
csv_path = os.path.join("data", "spotify_tracks.csv")

if not os.path.exists(csv_path):
    print("❌ ERROR: Could not find data/spotify_tracks.csv")
    exit(1)

df = pd.read_csv(csv_path).dropna()
print(f"   Loaded {len(df):,} rows")

# Limit to top 15 genres to keep accuracy high
TOP_N_GENRES = 15
top_genres = df["track_genre"].value_counts().nlargest(TOP_N_GENRES).index
df = df[df["track_genre"].isin(top_genres)]

# ── NEW: Create and save a searchable song database ──────────────────────────
print("🎵 Building searchable song index database...")
# Sort by popularity so that if duplicates exist, we match the most famous version
lookup_df = df.sort_values(by="popularity", ascending=False)
joblib.dump(lookup_df, "song_lookup.pkl")
print("   💾 Saved searchable track metadata to song_lookup.pkl")

# Extract top 10 unique tracks per genre for recommendations
unique_songs = df.drop_duplicates(subset=["track_name", "artists"])
genre_songs = {}
for genre in top_genres:
    top_tracks = unique_songs[unique_songs["track_genre"] == genre].nlargest(10, "popularity")
    genre_songs[genre] = top_tracks[["track_name", "artists"]].to_dict(orient="records")
joblib.dump(genre_songs, "genre_songs.pkl")

# Standard training exports
FEATURES = ["danceability", "energy", "tempo", "valence", "acousticness", "instrumentalness", "loudness", "speechiness"]
X = df[FEATURES]
y = df["track_genre"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

joblib.dump(X, "X.pkl")
joblib.dump(y_encoded, "y.pkl")
joblib.dump(encoder, "label_encoder.pkl")

print("\n✅ Setup complete! Run 'python3 train.py' next.")