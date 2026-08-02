# pyrefly: ignore [missing-import]
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
# pyrefly: ignore [missing-import]
import streamlit as st
import os 
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)



# Set environment variables for LangChain and Google Gemini
os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY') or ""
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY') or ""
os.environ['LANGCHAIN_PROJECT'] = os.getenv('LANGCHAIN_PROJECT') or ""


## Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Answer the user's question."),
        ("user", "Question: {question}")
    ]
)


# Streamlit functionality
st.title('LangChain Demo With the Google Gemini API, FREE LLM CHATBOT (OPEN SOURCE)')
input_text = st.text_input("Ask the Question to the Assistant")


# Calling the local Ollama LLM
llm = OllamaLLM(model="llama2")

# Output Parser
output_parser = StrOutputParser()

# Creating the chain using LangChain Expression Language (LCEL)
chain = prompt | llm | output_parser


# Showing the output
if input_text:
    try:
        with st.spinner("Generating response..."):
            response = chain.invoke({'question': input_text})
            st.success(response)
    except Exception as e:
        error_msg = str(e)
        if "10061" in error_msg or "refused" in error_msg.lower() or "connection" in error_msg.lower():
            st.error("🔴 **Ollama server is not running!** Please start it by running this command in a terminal: `ollama serve`")
        elif "api_key" in error_msg.lower() or "invalid" in error_msg.lower():
            st.error("🔴 **Google Gemini API Key Error**: The API key provided appears to be invalid or unauthorized. Please check your GOOGLE_API_KEY in the .env file.")
        else:
            st.error(f"An error occurred: {error_msg}")