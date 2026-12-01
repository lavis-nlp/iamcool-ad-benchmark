"""ExampleAutoencoder: a small, originally-written MLP autoencoder.

Not a reproduction of any paper -- it exists only so the pipeline is
runnable end-to-end (train/test/evaluate) before any real architecture is
integrated. See models/README.md for the interface every real architecture
must implement instead.
"""

import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        in_dim = configs.seq_len * configs.enc_in
        hidden = configs.d_model

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden // 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )
        self.seq_len = configs.seq_len
        self.enc_in = configs.enc_in

    def forward(self, x_enc):
        B = x_enc.shape[0]
        z = self.encoder(x_enc.reshape(B, -1))
        out = self.decoder(z)
        return out.reshape(B, self.seq_len, self.enc_in)
