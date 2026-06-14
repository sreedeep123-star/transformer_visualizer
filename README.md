# 🧠 Interactive Transformer Self-Attention Layer & Matrix Visualizer

A production-grade, modular implementation of a **Multi-Head Self-Attention (MHA)** mechanism built from scratch using **PyTorch**, paired with an interactive **Streamlit** dashboard. This project provides a step-by-step visual exploration of how Transformer decoders (like GPT) route information, apply causal constraints, and inject sequential coordinates.

## 🚀 Key Architectural Features
* **Custom Multi-Head Attention:** Built using highly parallelized tensor transformations (`view`, `permute`, `matmul`) matching industry-standard transformer blocks.
* **GPT-Style Causal Masking:** Implements an autoregressive lower-triangular mask to prevent tokens from looking into future sequence states.
* **Sinusoidal Positional Encoding:** Injects geometric sequence data using alternating sine/cosine frequency waves to make the attention mechanism position-aware.
* **Dynamic Visualization Matrix:** A live-updating Streamlit web application dashboard that charts cross-token attention weight profiles as heatmaps in real time.

---

## 📂 Project Structure
```text
transformer_visualizer/
│
├── attention.py            # Custom Multi-Head Self-Attention layer mathematical engine
├── positional_encoding.py  # Sinusoidal positional matrix generator 
├── visualizer.py           # Core matplotlib & seaborn heatmap projection utilities
├── app.py                  # Streamlit frontend reactive interface application dashboard
└── main.py                 # Static test-bench simulator execution script