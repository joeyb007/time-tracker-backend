from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
import os
from dotenv import load_dotenv
import json

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class ChatRequest(BaseModel):
    message: str

with open("week_data_classified.json", "r") as f:
    week_data = json.load(f)

def summarize_week_data(data):
    """Create a compact summary instead of sending raw JSON"""
    summary = []
    for date, slots in data.items():
        activities = {}
        moods = []
        for slot in slots:
            if slot:
                act = slot["activity"]
                activities[act] = activities.get(act, 0) + 1
                moods.append(slot["mood"])
        
        avg_mood = sum(moods) / len(moods) if moods else 0
        top_activities = sorted(activities.items(), key=lambda x: -x[1])[:5]
        summary.append(f"{date}: avg mood {avg_mood:.1f}, top activities: {top_activities}")
    
    return "\n".join(summary)

@app.post("/chat")
async def chat(request: ChatRequest):
    summary = summarize_week_data(week_data)
    system_prompt = f"""You are Joseph's personal assistant, speaking on his behalf to analyze his week. Here's a summary:
                        {summary}

                        Rules:
                        - Keep responses to 2-3 sentences max
                        - Be casual and conversational, like a friend
                        - Don't list things out, just give the key insight
                        - Use "I" not "Joseph"
                        """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.message}
        ]
    )
    
    return {"response": response.choices[0].message.content}
