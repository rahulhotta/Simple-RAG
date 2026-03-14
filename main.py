
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from ingestion import process_document, extract_pdf, extract_txt
from vector_db import QdrantService
from embedder import embed_text
from LLM import generate_context, LlmService
import uvicorn


app = FastAPI()
vector_db = QdrantService()
LLM = LlmService()
class ChatRequest(BaseModel):
    query: str


@app.post("/chat")
def chat(req: ChatRequest):

    # response = call_model(req.query)
    query_embedd = embed_text(req.query)
    document_context = vector_db.search(query_embedd)
    prompt = generate_context(document_context,req.query)

    response = LLM.call_model(prompt)
    return {
        "status": "success",
        "response": response
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if file.filename.endswith(".pdf"):
        text = await extract_pdf(file)

    elif file.filename.endswith(".txt"):
        text = await extract_txt(file)

    else:
        return {"error": "Unsupported file"}
    document_id = process_document(text,file.filename)

    return {
        "fileName": file.filename,
        "status": "success"
    }

if __name__ == '__main__':
    uvicorn.run(app, host="localhost", port=8000)