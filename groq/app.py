import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import WebBaseLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()


#Loading the API Key
groq_api_key=os.environ['GROQ_API_KEY']

if "vector" not in st.session_state:
    st.session_state.embeddings=OllamaEmbeddings(model="nomic-embed-text")

    #We are reading the content in this website: https://docs.langchain.com/langsmith/observability
    st.session_state.loader=WebBaseLoader("https://docs.langchain.com/langsmith/observability")
    st.session_state.docs=st.session_state.loader.load()
    st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs)
    st.session_state.vectorstore=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)


st.title("ChatGroq Demo")
llm=ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile")


prompt=ChatPromptTemplate.from_template(
    """
    Answer the question based on the provided context only.
    <context>
    {context}
    </context>
    Question: {input}
    """
)

document_chain = create_stuff_documents_chain(llm, prompt)
retriever = st.session_state.vectorstore.as_retriever()
retrieval_chain = create_retrieval_chain(retriever, document_chain)

prompt = st.text_input("Input your prompt here")


if prompt:
    response=retrieval_chain.invoke({
        "input":prompt
    })
    st.write(response['answer'])