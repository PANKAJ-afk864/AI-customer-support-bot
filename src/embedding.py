# src/embedding.py

import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

def preprocess_text(text):
    return text.lower().strip()

def generate_embeddings(csv_path='data/faq.csv', save_path='data/faq_embeddings.pkl'):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Preprocess questions
    df['question_clean'] = df['Question'].apply(preprocess_text)
    df['answer_clean'] = df['Answer'].apply(preprocess_text)

    # Load local embedding model
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Generate embeddings
    df['embedding'] = df['question_clean'].apply(lambda x: model.encode(x))

    # Convert embeddings to numpy arrays
    df['embedding'] = df['embedding'].apply(lambda x: np.array(x))

    # Save to pickle
    with open(save_path, 'wb') as f:
        pickle.dump(df, f)

    print(f"Embeddings generated and saved to {save_path}")

if __name__ == "__main__":
    generate_embeddings()
