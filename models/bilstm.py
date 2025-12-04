import torch
import torch.nn as nn

class BiLSTMSentiment(nn.Module):
    def __init__(self, vocab_size, embed_dim=200, lstm_dim=128, num_classes=2):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(lstm_dim * 2, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        h, _ = self.lstm(x)
        out = h[:, -1, :]     # last hidden state
        logits = self.fc(out)
        return logits
