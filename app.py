from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from transformers import T5Tokenizer, T5ForConditionalGeneration, BartTokenizer, BartForConditionalGeneration
import torch
from pydantic import BaseModel
from deep_translator import GoogleTranslator
from qa_model import router as qa_router

app = FastAPI(title="DeepSum - Summarization, QA & Translation")

# Allow frontend JS to work locally
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static & Templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

app.include_router(qa_router)

# Load Summarizers
class Summarizer:
    def __init__(self, model_type="t5"):
        self.device = "cpu"
        if model_type == "t5":
            self.tokenizer = T5Tokenizer.from_pretrained("t5-large")
            self.model = T5ForConditionalGeneration.from_pretrained("t5-large").to(self.device)
        else:
            self.tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
            self.model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn").to(self.device)

    def summarize(self, text, max_length=150, min_length=50):
        inputs = self.tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=1024, truncation=True).to(self.device)
        summary_ids = self.model.generate(inputs, max_length=max_length, min_length=min_length, num_beams=4, early_stopping=True)
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

t5_summarizer = Summarizer("t5")
bart_summarizer = Summarizer("bart")

# Request Models
class SummarizeRequest(BaseModel):
    text: str
    model: str = "t5"

class TranslateRequest(BaseModel):
    text: str
    target_lang: str

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("1.html", {"request": request})

@app.post("/summarize/")
async def summarize(request: SummarizeRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="Text is required for summarization.")

    summarizer = t5_summarizer if request.model == "t5" else bart_summarizer
    summary = summarizer.summarize(request.text)
    return {"summary": summary}

@app.post("/translate/")
async def translate(req: TranslateRequest):
    if not req.text or not req.target_lang:
        raise HTTPException(status_code=400, detail="Both text and target language required.")

    translated = GoogleTranslator(source="auto", target=req.target_lang).translate(req.text)
    return {"translated_text": translated}
