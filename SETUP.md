# 🎵 Music Genre Classifier — Setup Guide

## Step 1: Get the Dataset from Kaggle

1. Go to https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
2. Click **Sign In** (or create a free account if you don't have one)
3. Click the **Download** button (top-right of the dataset page)
4. You'll get a zip file — unzip it and find **dataset.csv**
5. Rename it to **spotify_tracks.csv** and place it in the `data/` folder of this project

---

## Step 2: Set Up Your Project Folder

Create this folder structure on your computer:

```
genre-classifier/
├── data/
│   └── spotify_tracks.csv    ← put the Kaggle file here
├── prepare.py
├── train.py
├── app.py
├── index.html
└── requirements.txt
```

Copy each `.py` file and `index.html` from the files I gave you into the right spots.

---

## Step 3: Install Python & Dependencies

**If you don't have Python installed:**
- Go to https://www.python.org/downloads/
- Download Python 3.10 or newer
- Install it (check "Add Python to PATH" during install on Windows)

**Then open a terminal (Command Prompt on Windows, Terminal on Mac) and run:**

```bash
pip install -r requirements.txt
```

This installs everything the project needs. It may take a minute.

---

## Step 4: Prepare the Data

```bash
python prepare.py
```

You should see: `✅ Data prepared. X rows, Y genres.`

---

## Step 5: Train the Model

```bash
python train.py
```

This takes **1–5 minutes** depending on your computer.
You should see something like: `✅ Model trained! Accuracy: 63.2%`

Two files will appear: `genre_model.pkl` and `label_encoder.pkl` — these are your saved model.

---

## Step 6: Start the Server

```bash
python app.py
```

You should see: `Running on http://127.0.0.1:5000`

**Leave this terminal window open.**

---

## Step 7: Open the App

Open `index.html` in your browser (just double-click the file).

Move the sliders — you'll see genre predictions update live! 🎉

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: spotify_tracks.csv` | Make sure the CSV is in the `data/` folder |
| UI shows "error" | Make sure `python app.py` is still running |
| Low accuracy (~40%) | Normal — try limiting to 10 genres in `prepare.py` |

---

## Understanding Your Accuracy

You'll likely get **55–70% accuracy**. That's actually great for this problem!
Why? You're predicting genre from 8 numbers alone — no lyrics, no actual audio.
A human couldn't reliably do that either. Mention this in your presentation.
