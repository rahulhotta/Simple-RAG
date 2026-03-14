from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP
from embedder import embed_text
from fastapi import UploadFile
from pypdf import PdfReader
import io
import uuid
from datetime import datetime,timezone
from vector_db import QdrantService

async def extract_pdf(file: UploadFile):

    contents = await file.read()
    pdf = PdfReader(io.BytesIO(contents))

    text = ""

    for page in pdf.pages:
        text += page.extract_text()

    return text

async def extract_txt(file: UploadFile):
    contents = await file.read()
    text = contents.decode("utf-8")
    return text

def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = splitter.split_text(text)
    print("total Chunks: ", len(chunks))
    return chunks

def process_document(text, document_name):

    chunks = chunk_text(text)
    embeddings = embed_text(chunks)

    document_id = str(uuid.uuid4())

    records = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):

        record = {
            "id": str(uuid.uuid4()),   # vector id for qdrant
            "vector": embedding,

            "payload": {
                "embedding_id": str(uuid.uuid4()),
                "document_id": document_id,
                "chunk_id": i,
                "chunk_text": chunk,
                "source": document_name,
                "created_at": datetime.now(timezone.utc).isoformat()
            }
        }

        records.append(record)

        # store embeddings in qdrant
    qdrant = QdrantService()
    qdrant.store_embeddings(records)

    return document_id