from preprocessing.clean_text import clean_lyrics
from preprocessing.tokenize import encode_text
from models.bilstm import BiLSTMSentiment
import torch

def predict_sentiment(model, vocab, lyrics):
    cleaned = clean_lyrics(lyrics)
    encoded = encode_text(cleaned, vocab)
    x = torch.tensor(encoded).unsqueeze(0)

    logits = model(x)
    pred = torch.argmax(logits, dim=1).item()

    return "positive" if pred == 1 else "negative"
