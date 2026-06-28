import os

from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File

from app.rag import process_resume
from app.rag import ask_resume

app = FastAPI()


@app.get("/")
def home():

    return {
        "message": "CareerGPT Running"
    }


@app.post("/upload")

async def upload_resume(file: UploadFile = File(...)):

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    process_resume(file_path)

    return {
        "message": "Resume processed successfully"
    }


@app.get("/chat")

def chat(question: str):

    answer = ask_resume(question)

    return {
        "question": question,
        "answer": answer
    }