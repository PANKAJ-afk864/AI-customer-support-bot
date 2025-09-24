import streamlit as st
import requests

st.set_page_config(page_title="AI Customer Support Chatbot", page_icon="🤖")

st.title("🤖 Customer Support Chatbot")
st.write("Ask any question about our services!")

# Input text box
user_question = st.text_input("Your Question:")

if st.button("Ask"):
    if user_question:
        # Option 1: Call FastAPI endpoint
        try:
            response = requests.post(
                "http://127.0.0.1:8000/ask",
                json={"question": user_question}
            )
            answer = response.json().get("answer")
            st.success(answer)
        except:
            st.error("Error: Could not connect to backend.")
