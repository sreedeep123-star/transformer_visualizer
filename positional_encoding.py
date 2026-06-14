# positional_encoding.py
import torch
import torch.nn as nn
import numpy as np

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_seq_len=100):
        super(PositionalEncoding, self).__init__()
        
        # Create a matrix of shape [max_seq_len, embed_dim] filled with zeros
        pe = torch.zeros(max_seq_len, embed_dim)
        
        # Vector of positions: [max_seq_len, 1]
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        
        # Compute the division term in log space for numerical stability
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-np.log(10000.0) / embed_dim))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add a batch dimension: [1, max_seq_len, embed_dim]
        pe = pe.unsqueeze(0)
        
        # register_buffer ensures the matrix is saved with the model but not trained via gradients
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [Batch_Size, Seq_Len, Embed_Dim]
        # Add the positional encodings to the input embeddings up to the current sequence length
        x = x + self.pe[:, :x.size(1)]
        return x