from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Text Summarizer App", description="Text Summarization using T5", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

checkpoint_dir = BASE_DIR / "checkpoint-176784"


device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained(
    checkpoint_dir,
    local_files_only=True
).to(device)
model.eval()

templates = Jinja2Templates(
    directory=str(BASE_DIR / "frontend")
)

class DialogueInput(BaseModel):
    dialogue: str


def clean_data(text):
  text = re.sub(r"\r\n", " ", text)
  text = re.sub(r"\s+", " ", text)
  text = re.sub(r"<.*>", "", text)
  return text.strip().lower()

def summarize_dialogue(dialogue: str) -> str:

    cleaned_text = clean_data(dialogue)

    # print("INPUT:")
    # print(cleaned_text)

    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        max_length=512,
        truncation=True,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

      output_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=60,
        num_beams=4,
        no_repeat_ngram_size=2,
      )

    # print("OUTPUT IDS:")
    # print(output_ids)

    # print("DECODED:")
    # print(tokenizer.decode(output_ids[0]))

    summary = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    # print("SUMMARY:")
    # print(repr(summary))

    return summary

@app.post("/summarize")
async def summarize(dialogue_input: DialogueInput):
   summary = summarize_dialogue(dialogue_input.dialogue)
  #  print("Sumaary:", summary)
   return summary
   
