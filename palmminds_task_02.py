

import os
import json
import sqlite3
import numpy as np
import redis
from groq import Groq
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from pydantic import BaseModel

apiKey=os.getenv("GROQ_API_KEY")
app = FastAPI()
client = Groq(api_key=apiKey)
redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
embed_model = SentenceTransformer("all-MiniLM-L6-v2") 


db_conn = sqlite3.connect("bookings.db", check_same_thread=False)
db_cursor = db_conn.cursor()
db_cursor.execute("""
    CREATE TABLE IF NOT EXISTS bookings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT, email TEXT, date TEXT, time TEXT
    )
""")
db_conn.commit()


documents = [
    "Interviews are conducted remotely via Zoom.",
    "The interview process consists of 2 rounds: technical and behavioral.",
    "Working hours are 9 AM to 5 PM EST."
]


doc_embeddings = embed_model.encode(documents, normalize_embeddings=True)

def retrieve_context(query: str) -> str:
    """Simple manual RAG retrieval using cosine similarity."""
    q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
    scores = doc_embeddings @ q_emb  
    return documents[int(np.argmax(scores))]


def get_history(session_id: str) -> list:
    """Fetch multi-turn history from Redis."""
    raw = redis_client.lrange(f"chat_history:{session_id}", 0, -1)
    return [json.loads(msg) for msg in raw]

def add_message(session_id: str, role: str, content: str):
    """Save message to Redis for multi-turn context."""
    redis_client.rpush(f"chat_history:{session_id}", json.dumps({"role": role, "content": content}))

tools = [
    {
        "type": "function",
        "function": {
            "name": "book_interview",
            "description": "Book an interview when the user provides name, email, date, and time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "time": {"type": "string", "description": "HH:MM"}
                },
                "required": ["name", "email", "date", "time"]
            }
        }
    }
]

def save_booking(args: dict) -> int:
    """Store booking info in SQLite."""
    db_cursor.execute(
        "INSERT INTO bookings (name, email, date, time) VALUES (?, ?, ?, ?)",
        (args["name"], args["email"], args["date"], args["time"])
    )
    db_conn.commit()
    return db_cursor.lastrowid

# --- 5. API Endpoint ---
class ChatRequest(BaseModel):
    session_id: str
    query: str

@app.post("/chat")
def chat(req: ChatRequest):
    # 1. Retrieve context
    context = retrieve_context(req.query)
    system_prompt =  (
        f"You are an HR assistant. Use this context if relevant: {context}\n\n"
        "If the user wants to book an interview, you MUST collect their name, email, date (YYYY-MM-DD), and time (HH:MM). "
        "Do NOT call the book_interview function until you have explicitly asked for and received ALL FOUR pieces of information from the user. "
        "If any information is missing, ask the user for it in plain text. DO NOT guess or make up values."
    )

    # 2. Build messages with multi-turn history
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(get_history(req.session_id))
    messages.append({"role": "user", "content": req.query})

    # 3. Call LLM (Groq, OpenAI-compatible)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=tools
    )
    msg = response.choices[0].message

    # 4. Handle tool call for booking
    if msg.tool_calls:
        call = msg.tool_calls[0]
        if call.function.name == "book_interview":
            try:
                args = json.loads(call.function.arguments)
            except json.JSONDecodeError:
                args = {}
            
            # VALIDATION: Check if all fields exist and aren't empty/placeholder
            required = ["name", "email", "date", "time"]
            missing = [k for k in required if not args.get(k) or str(args.get(k)).strip().lower() in ["", "n/a", "unknown", "null", "none", "tbd"]]
            
            if missing:
                # LLM tried to book with missing data. Reject and ask for the missing fields.
                reply = f"I'd be happy to book the interview, but I still need your {', '.join(missing)} to proceed. Could you please provide them?"
                add_message(req.session_id, "user", req.query)
                add_message(req.session_id, "assistant", reply)
                return {"reply": reply}
            
            # All data is present and valid, save to database
            booking_id = save_booking(args)
            reply = f"Interview booked successfully! Booking ID: {booking_id} for {args['name']} on {args['date']} at {args['time']}."
            
            add_message(req.session_id, "user", req.query)
            add_message(req.session_id, "assistant", reply)
            return {"reply": reply, "booking_id": booking_id}

    # 5. Normal response
    reply = msg.content
    add_message(req.session_id, "user", req.query)
    add_message(req.session_id, "assistant", reply)

    return {"reply": reply}