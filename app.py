# app.py
import streamlit as st
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from attention import CustomMultiHeadAttention
from positional_encoding import PositionalEncoding  # Imported the new layer

# 1. Page Configuration
st.set_page_config(page_title="Transformer Attention Explorer", layout="wide")
st.title("🧠 Transformer Self-Attention Layer & Matrix Visualizer")
st.write("Type a sequence below to see how self-attention maps relationships in real-time.")

# 2. Sidebar Controls
st.sidebar.header("Model Configuration")
text_input = st.sidebar.text_area("Input Text Sequence:", "The AI built a neural network")
num_heads = st.sidebar.slider("Number of Attention Heads:", min_value=1, max_value=8, value=4, step=1)
use_causal_mask = st.sidebar.checkbox("Apply GPT-style Causal Mask", value=True)

# 3. Process Input Tokens (This defines 'tokens' and 'seq_len' before they are checked!)
tokens = text_input.split()
seq_len = len(tokens)

if seq_len == 0:
    st.warning("Please type a valid sequence of words.")
else:
    # Hyperparameters based on setup
    embed_dim = num_heads * 8  # Keeps embed_dim divisible by num_heads securely
    
    # Generate mock embeddings for the input
    torch.manual_seed(42)
    mock_embeddings = torch.randn(1, seq_len, embed_dim)

    # 4. Initialize and Apply Positional Encodings
    pos_encoder = PositionalEncoding(embed_dim=embed_dim, max_seq_len=seq_len)
    contextual_embeddings = pos_encoder(mock_embeddings)  # Spatial context injected here

    # 5. Construct Causal Mask if toggled
    if use_causal_mask:
        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1) == 0
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(1)
    else:
        causal_mask = None

    # 6. Execute Custom Attention Layer using the contextualized embeddings
    mha_layer = CustomMultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads)
    with torch.no_grad():
        _ = mha_layer(contextual_embeddings, mask=causal_mask)
    
    # Extract cached attention maps [Num_Heads, Seq_Len, Seq_Len]
    attention_maps = mha_layer.last_attention_weights[0]

    # 7. Display Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Sequence Length", f"{seq_len} Tokens")
    col2.metric("Total Embedding Dim", f"{embed_dim}")
    col3.metric("Dimension Per Head", f"{embed_dim // num_heads}")

    st.markdown("---")
    st.subheader("📊 Individual Attention Head Projections")

    # 8. Render Heatmaps Side-by-Side dynamically
    for i in range(0, num_heads, 2):
        row_cols = st.columns(2)
        for j in range(2):
            head_idx = i + j
            if head_idx < num_heads:
                with row_cols[j]:
                    fig, ax = plt.subplots(figsize=(6, 4.5))
                    matrix = attention_maps[head_idx].cpu().numpy()
                    
                    sns.heatmap(
                        matrix, 
                        annot=True, 
                        fmt=".2f", 
                        cmap="viridis",
                        xticklabels=tokens, 
                        yticklabels=tokens,
                        ax=ax,
                        cbar_kws={'label': 'Weight'}
                    )
                    ax.set_title(f"Attention Map: Head {head_idx}")
                    ax.set_xlabel("Keys")
                    ax.set_ylabel("Queries")
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)