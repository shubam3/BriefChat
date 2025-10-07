from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from .model import get_summarizer
from .preprocess import preprocess_dialogue
from pathlib import Path

app = FastAPI(title="Dialogue Summarization (DSM) API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SummarizeRequest(BaseModel):
    dialogue: str
    add_tags: bool = True


class SummarizeResponse(BaseModel):
    summary: str


summarize = get_summarizer()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def root():
    index_path = Path(__file__).parent.parent / "templates" / "index.html"
    return index_path.read_text(encoding="utf-8")


@app.post("/summarize", response_model=SummarizeResponse)
async def summarize_dialogue(req: SummarizeRequest):
    cleaned = preprocess_dialogue(req.dialogue, add_tags=req.add_tags)
    summary = summarize(cleaned)
    return SummarizeResponse(summary=summary)