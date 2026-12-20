"""Recurrent classifiers that predict 5 defects for a candy."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNNClassifier(nn.Module):
    """Vanilla RNN over the sensor series, final hidden state to 5 defect logits."""

    def __init__(self, input_size, hidden_size, num_layers, bidirectional, dropout, n_defects):
        super().__init__()
        self.bidirectional = bidirectional
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        if bidirectional:
            features = 2 * hidden_size
        else:
            features = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(features, n_defects)

    def forward(self, x, lengths):
        """x: (batch, max_length, input_size), lengths: (batch,). Returns logits (batch, n_defects)."""
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.rnn(packed)
        if self.bidirectional:
            last_forward = h_n[-2]
            last_backward = h_n[-1]
            hidden = torch.cat([last_forward, last_backward], dim=1)
        else:
            hidden = h_n[-1]
        hidden = self.dropout(hidden)
        logits = self.head(hidden)
        return logits


def build_rnn_classifier(config):
    """Build RNNClassifier from a config dict."""
    model = RNNClassifier(
        input_size=config["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        bidirectional=config["bidirectional"],
        dropout=config["dropout"],
        n_defects=config["n_defects"],
    )
    return model


class LSTMClassifier(nn.Module):
    """LSTM over the sensor series, final hidden state to 5 defect logits."""

    def __init__(self, input_size, hidden_size, num_layers, bidirectional, dropout, n_defects):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        if bidirectional:
            features = 2 * hidden_size
        else:
            features = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(features, n_defects)

    def forward(self, x, lengths):
        """x: (batch, max_length, input_size), lengths: (batch,). Returns logits (batch, n_defects)."""
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, c_n) = self.lstm(packed)
        if self.bidirectional:
            last_forward = h_n[-2]
            last_backward = h_n[-1]
            hidden = torch.cat([last_forward, last_backward], dim=1)
        else:
            hidden = h_n[-1]
        hidden = self.dropout(hidden)
        logits = self.head(hidden)
        return logits


def build_lstm_classifier(config):
    """Build LSTMClassifier from a config dict."""
    model = LSTMClassifier(
        input_size=config["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        bidirectional=config["bidirectional"],
        dropout=config["dropout"],
        n_defects=config["n_defects"],
    )
    return model
