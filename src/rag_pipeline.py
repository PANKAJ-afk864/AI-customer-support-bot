# src/rag_pipeline.py

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Load local LLM
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
llm_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

# Cosine similarity
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# Retrieve top FAQs
def retrieve_faq(query, df, top_k=2):
    query_vec = embed_model.encode(query)
    df['similarity'] = df['embedding'].apply(lambda x: cosine_similarity(x, query_vec))
    top_faqs = df.sort_values(by='similarity', ascending=False).head(top_k)
    return top_faqs['Answer'].tolist()

# Generate answer using context
def generate_answer(query, df, top_k=2):
    top_answers = retrieve_faq(query, df, top_k)
    context = "\n".join(top_answers)
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = llm_model.generate(**inputs, max_length=150)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

