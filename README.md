Amazon Review Text Generator using LSTM:

Project Overview:

This project builds a deep learning model to generate Amazon-style product reviews using LSTM (Long Short-Term Memory).

Features:

- Data cleaning and preprocessing
- Outlier detection using boxplot
- Tokenization and sequence generation
- LSTM-based text generation
- Custom text generation with temperature sampling

Model Details:

- Embedding Layer
- Stacked LSTM Layers
- Dropout for regularization
- Sparse categorical crossentropy

Dataset:

- Amazon review dataset
- Removed outliers using IQR method

Tech Stack:

- Python
- TensorFlow / Keras
- Pandas, NumPy
- Matplotlib

Results:

- Accuracy: ~18%
- Loss: ~4.3
- Generated realistic review-like sentences

Example Output:

Input:
this product is

Output:
this product is very good and easy to use for daily purpose

How to Run:

pip install -r requirements.txt
python generate.py

Future Improvements:

- Use pre-trained embeddings (GloVe)
- Try Transformer models
- Improve grammar using advanced models

Author:
Priyadharshini.S