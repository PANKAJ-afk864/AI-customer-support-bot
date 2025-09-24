import streamlit as st
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load FAQ embeddings
with open('data/faq_embeddings.pkl', 'rb') as f:
    df = pickle.load(f)
df['embedding'] = df['embedding'].apply(lambda x: np.array(x))

# Load models
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
llm_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

# Cosine similarity
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# RAG functions
def retrieve_faq(query, df, model, top_k=2):
    query_vec = model.encode(query)
    df['similarity'] = df['embedding'].apply(lambda x: cosine_similarity(x, query_vec))
    top_faqs = df.sort_values(by='similarity', ascending=False).head(top_k)
    return top_faqs['Answer'].tolist()

def generate_answer(query):
    top_answers = retrieve_faq(query, df, embed_model)
    context = "\n".join(top_answers)
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = llm_model.generate(**inputs, max_length=150)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# Streamlit UI
st.title("🤖 Customer Support Chatbot")
user_question = st.text_input("Your Question:")

if st.button("Ask"):
    if user_question:
        answer = generate_answer(user_question)
        st.success(answer)
