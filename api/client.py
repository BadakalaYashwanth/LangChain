import requests
import streamlit as st


# Interacts with the /essay route (Google Gemini)
def get_essay_response(input_text: str):
    response = requests.post(
        'http://localhost:8000/essay/invoke',
        json={'input': {'topic': input_text}}
    )
    if response.status_code == 200:
        return response.json()['output']['content']
    else:
        return f"Error {response.status_code}: {response.text}"


# Interacts with the /answer route (Google Gemini)
def get_answer_response(input_text: str):
    response = requests.post(
        "http://localhost:8000/answer/invoke",
        json={'input': {'question': input_text}}
    )
    if response.status_code == 200:
        return response.json()['output']['content']
    else:
        return f"Error {response.status_code}: {response.text}"


st.title('LangChain Demo with Google Gemini API')
input_text = st.text_input("Write an essay on a topic")
input_text1 = st.text_input("Ask a question")


if input_text:
    st.write(get_essay_response(input_text))

if input_text1:
    st.write(get_answer_response(input_text1))