import uvicorn
import os
from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langserve import add_routes
from dotenv import load_dotenv


# Load .env from the project root
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(dotenv_path, override=True)

# Set environment variables for Google Gemini
os.environ['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY') or ""


# Creating a FastAPI app
app = FastAPI(
    title="Langchain Server",
    version="1.0",
    description="A Simple API Server"
)


# Google Gemini model
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")


# Prompt templates
prompt1 = ChatPromptTemplate.from_template("Write a short essay about {topic} in under 200 words.")
prompt2 = ChatPromptTemplate.from_template("Answer this question: {question}. Keep it under 200 characters.")


# Adding routes - both use Google Gemini
add_routes(
    app,
    prompt1 | model,
    path="/essay"
)

add_routes(
    app,
    prompt2 | model,
    path="/answer"
)


if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
