import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing.clean_text import clean_lyrics
from preprocessing.tokenize import build_vocab, encode_text
from training.dataset import LyricsDataset
from training.train import train_model
from training.evaluate import evaluate
from utils.config import CONFIG

import torch
from torch.utils.data import DataLoader

# ------------------------------
# 1. Load dataset
# ------------------------------
print("Loading dataset...")
df = pd.read_csv("data/raw/lyrics.csv")

# Expecting columns: "lyrics", "sentiment"
df["lyrics"] = df["lyrics"].astype(str).apply(clean_lyrics)

texts = df["lyrics"].tolist()
labels = df["sentiment"].tolist()

# ------------------------------
# 2. Build vocabulary
# ------------------------------
print("Building vocabulary...")
vocab = build_vocab(texts, min_freq=2)

# ------------------------------
# 3. Encode lyrics into sequences
# ------------------------------
print("Encoding text...")
encoded = [encode_text(t, vocab, max_len=300) for t in texts]

# ------------------------------
# 4. Train-validation split
# ------------------------------
train_x, val_x, train_y, val_y = train_test_split(
    encoded, labels, test_size=0.1, random_state=42
)

train_dataset = LyricsDataset(train_x, train_y)
val_dataset   = LyricsDataset(val_x, val_y)

train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=CONFIG["batch_size"])

# ------------------------------
# 5. Train the model
# ------------------------------
print("Training model...")

model = train_model(train_dataset, val_dataset, vocab, CONFIG)

# ------------------------------
# 6. Evaluate the model
# ------------------------------
print("Evaluating model...")

metrics = evaluate(model, val_loader)

print("\n📊 FINAL METRICS:")
print(f"Accuracy = {metrics['accuracy']:.4f}")
print(f"F1 Score = {metrics['f1']:.4f}")

# ------------------------------
# 7. Save model + vocab
# ------------------------------
torch.save(model.state_dict(), "model_sentiment.pth")

import pickle
with open("vocab.pkl", "wb") as f:
    pickle.dump(vocab, f)

print("\n🎉 Training complete!")
print("Model saved as model_sentiment.pth")
print("Vocabulary saved as vocab.pkl")
