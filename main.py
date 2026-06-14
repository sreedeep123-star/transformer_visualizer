# main.py
import torch
from attention import CustomMultiHeadAttention
from visualizer import visualize_attention

def main():
    tokens = ["The", "AI", "built", "a", "neural", "network"]
    seq_len = len(tokens)
    embed_dim = 32
    num_heads = 4

    # 1. Mock Input Embeddings
    torch.manual_seed(123)
    mock_embeddings = torch.randn(1, seq_len, embed_dim)

    # 2. Create a Causal Mask (Lower Triangular Matrix)
    # torch.triu(..., diagonal=1) selects the upper triangle. 
    # Setting it == 0 creates a mask where the lower triangle is True (1) and upper is False (0).
    causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1) == 0
    
    # Reshape mask to align with MHA dimensions: [Batch, Heads, Seq_Len, Seq_Len]
    # PyTorch broadcasting handles the batch and head dimensions seamlessly.
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(1) 

    # 3. Initialize model and pass the mask into the forward pass
    mha_layer = CustomMultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads)
    _ = mha_layer(mock_embeddings, mask=causal_mask)

    # 4. Extract attention weights for the first item in the batch
    cached_weights = mha_layer.last_attention_weights[0]

    print("Execution successful! Displaying Masked Attention maps...")
    
    # Visualize Head 0 under the causal constraint
    visualize_attention(
        cached_weights[0], 
        tokens, 
        title="GPT-Style Causal Attention Map (Head 0)"
    )

if __name__ == "__main__":
    main()