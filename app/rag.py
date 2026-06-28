import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DB_DIR = "chroma_db"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def process_resume(pdf_path):

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    embeddings = get_embeddings()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )


def ask_resume(question):

    embeddings = get_embeddings()

    vectordb = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    docs = vectordb.similarity_search(
        question,
        k=4
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)
    

    prompt = f"""
You are an AI Career Assistant.

Use the resume context below to answer the question.

Resume Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    return response.content