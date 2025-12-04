import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.dataset import LyricsDataset
from models.bilstm import BiLSTMSentiment

def train_model(train_data, val_data, vocab, config):

    model = BiLSTMSentiment(
        vocab_size=len(vocab),
        embed_dim=config["embed_dim"],
        lstm_dim=config["lstm_dim"],
        num_classes=config["num_classes"]
    )

    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_data, batch_size=config["batch_size"])

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}"):
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Train Loss: {total_loss / len(train_loader):.4f}")

    return model
