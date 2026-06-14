# visualizer.py
import torch
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_attention(attention_matrix, tokens, title="Attention Matrix Heatmap"):
    if torch.is_tensor(attention_matrix):
        matrix = attention_matrix.cpu().numpy()
    else:
        matrix = attention_matrix

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix, 
        annot=True, 
        fmt=".2f", 
        cmap="viridis", 
        xticklabels=tokens, 
        yticklabels=tokens,
        cbar_kws={'label': 'Attention Weight'}
    )
    plt.xlabel("Keys")
    plt.ylabel("Queries")
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()