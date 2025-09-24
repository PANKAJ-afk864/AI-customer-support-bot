# 🤖 AI Customer Support Chatbot

An end-to-end AI-powered customer support chatbot built with **local embeddings, retrieval-augmented generation (RAG), and a small LLM**, with a FastAPI backend and interactive Streamlit frontend. Designed to answer FAQs accurately and efficiently while being fully offline-friendly.

---

## **Table of Contents**
1. [Project Overview](#project-overview)  
2. [Features](#features)  
3. [Project Architecture](#project-architecture)  
4. [Installation](#installation)  
5. [Usage](#usage)  
6. [Project Phases & Learning](#project-phases--learning)  
7. [Future Enhancements](#future-enhancements)  
8. [License](#license)  

---

## **Project Overview**

This project demonstrates a **real-world AI application** combining:

- Text data preprocessing  
- Semantic embeddings for FAQs  
- RAG pipeline for accurate answers  
- Local LLM generation (`google/flan-t5-small`)  
- FastAPI backend for serving responses  
- Streamlit frontend for interactive user experience  
- Logging and basic MLOps for production readiness  

The goal is to **showcase full-stack AI engineering skills**: data, models, deployment, and user interface.

---

## **Features**

- Retrieves relevant FAQs based on semantic similarity  
- Generates natural language answers with a local LLM  
- Interactive frontend for users via Streamlit  
- API backend via FastAPI (ready for integration with web or mobile apps)  
- Local embeddings (no API key required)  
- Query logging for monitoring and future retraining  

---

## **Project Architecture**

```text
ai-customer-support-bot/
│── data/                  # Raw and processed FAQ datasets
│── notebooks/             # Experiments and preprocessing notebooks
│── src/
│    ├── api.py            # FastAPI backend
│    ├── frontend.py       # Streamlit frontend
│    ├── embeddings.py     # Embedding generation scripts
│    └── utils.py          # Helper functions
│── tests/                 # Unit tests (optional)
│── docker/                # Dockerfile (optional)
│── README.md
│── requirements.txt

Workflow:

User query → Streamlit frontend
Query sent to FastAPI backend
RAG pipeline:
Compute embedding of query
Retrieve top FAQs via cosine similarity
Feed retrieved context to local LLM
Answer generated → sent back to frontend
Queries logged for monitoring/retraining

## *Installation*

##Clone the repository:##

git clone https://github.com/your-username/ai-customer-support-bot.git
cd ai-customer-support-bot

Create a virtual environment and activate it:

python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows