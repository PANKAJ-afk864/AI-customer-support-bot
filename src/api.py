# src/api.py

from fastapi import FastAPI
from pydantic import BaseModel
import pickle
from .rag_pipeline import generate_answer


# Load preprocessed FAQ embeddings
with open('data/faq_embeddings.pkl', 'rb') as f:
    df = pickle.load(f)

# FastAPI app
app = FastAPI(title="AI Customer Support Chatbot")

# Request schema
class Query(BaseModel):
    question: str

# API endpoint
@app.post("/ask")
def ask_question(query: Query):
    answer = generate_answer(query.question, df)
    return {"question": query.question, "answer": answer}
