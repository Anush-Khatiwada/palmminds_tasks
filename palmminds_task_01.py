import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient,models
import os 
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import (TextLoader,PyPDFLoader)
import uuid
import sqlite3
from sentence_transformers import SentenceTransformer


app=FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
embedding_model= SentenceTransformer('all-MiniLM-L6-v2')
qdrant = QdrantClient(host="localhost", port=6333)
Collection_name="document_ingestion_qdrant"
similarity_threshold=0.5

if not qdrant.collection_exists(Collection_name):
    qdrant.create_collection(
        collection_name=Collection_name,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
    )

@app.post("/ingest")
async def ingest(strategy: str = Form(...), file: UploadFile = File(...)):
    if(file.filename.endswith(".txt")):
        text = file.file.read().decode("utf-8", errors="ignore")
    elif(file.filename.endswith(".pdf")):
        from pypdf import PdfReader
        reader = PdfReader(file.file)
        text = "".join([page.extract_text() or "" for page in reader.pages])
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    chunks=[]
    if strategy=="semantic":
        model = embedding_model
        sentences = text.split('.')
        embeddings = model.encode(sentences)
        if not text.strip():
            raise HTTPException(status_code=400, detail="No extractable text in file")
        current_chunk = [sentences[0]]
        
        for i in range(1, len(sentences)):
            # Calculate cosine similarity between consecutive sentences
            similarity = np.dot(embeddings[i-1], embeddings[i]) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )
            
            if similarity < similarity_threshold:
                chunks.append('. '.join(current_chunk))
                current_chunk = [sentences[i]]
            else:
                current_chunk.append(sentences[i])
        
        chunks.append('. '.join(current_chunk))

    elif strategy=="recursive":
        splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""])
        chunks=splitter.split_text(text)

    points=[]
    points_id=0
    # vectors=embedding_model.encode(chunks).tolist()
    doc_id=str(uuid.uuid4())
    for chunk_idx,chunk in enumerate(chunks):
        vectors=embedding_model.encode(chunk).tolist()
        points.append(
            models.PointStruct(
                id=points_id,
                vector=vectors,
                payload={"doc_id": doc_id, "text": chunk, "filename": file.filename, "chunk_index":chunk_idx},
            )
        )
        points_id+=1

    qdrant.upload_points(collection_name=Collection_name,points=points)
    conn = sqlite3.connect("palmminds_task_01.db")
    conn.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT, filename TEXT, strategy TEXT, chunks INTEGER)")
    conn.execute("INSERT INTO documents VALUES (?, ?, ?, ?)", (doc_id, file.filename, strategy, len(chunks)))
    conn.commit()
    conn.close()
    return {"document_id": doc_id, "chunks_created": len(chunks), "strategy":strategy}

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/search")
async def search(req : SearchRequest):
    result=qdrant.query_points(
        collection_name=Collection_name,
        query=embedding_model.encode(req.query).tolist(),
        limit=req.top_k
    )
    response = []
    for point in result.points:
        response.append({
            "filename": point.payload["filename"],
            "doc_id": point.payload["doc_id"],
            "chunk_index": point.payload["chunk_index"],
            "score": point.score,
            "text": point.payload["text"][:80]
        })

    return {"results": response}
