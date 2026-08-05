# FastApi--> it is a moden python based web framework 
# we create this to build bassicaly api very fast and easy to use
# clint- user interect with ui as a action  
# and server is the backend which is responsible for processing the data
# and send the response to the clint
# server- clint request the server and server response to the clint with data
# uvicorn  is a lightning-web server 
# fastapi is a modern web framework
from fastapi import FastAPI,Request
from pydantic import BaseModel
import torch
import re
from transformers import T5ForConditionalGeneration, T5Tokenizer
from fastapi.templating import Jinja2Templates #ui
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# initialize the our fastapi app
app = FastAPI(title="Text Summarization App", description="A simple text summarization app using FastAPI and T5", version="1.0")
#model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model/saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model/saved_summary_model")

# device configuration

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model.to(device)

# templating
templates = Jinja2Templates(directory=".")

#Input Schema for dialogue ==>string
class DialogueInput(BaseModel):
    dialogue: str

def cleaned_data(text):
    text=re.sub(r"\r\n"," ",text) #lines
    text=re.sub(r"\s+"," ",text) #spaces
    text=re.sub("<.*?>"," ",text) #html tag <p>,<h1>
    text=text.strip().lower()#converting to lowercase and concatinate
    return text   

def summarize_dialogue(dialogue:str)-> str:
  dialogue = cleaned_data(dialogue) # Ensure data is cleaned
  # Tokenize the input dialogue
  encoded_input = tokenizer(
      dialogue,
      padding="max_length",
      max_length=512,
      truncation=True,
      return_tensors='pt'
  )

  # Explicitly move input tensors to the device (CPU/GPU/MPS)
  input_ids = encoded_input["input_ids"].to(device)
  attention_mask = encoded_input["attention_mask"].to(device)

  # Ensure the model is on the correct device (already done once, but harmless to re-check)
  model.to(device)

  # Generate the summary using the model
  target = model.generate(
      input_ids=input_ids,
      attention_mask=attention_mask,
      max_length=150,
      num_beams=4,
      early_stopping=True
  )

  # Decode the generated token IDs back into human-readable text
  summary = tokenizer.decode(target[0], skip_special_tokens=True)#EOS #SEP
  return summary

# Api endpoint for summarization
@app.post("/summary/")
async def create_item(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}


@app.get("/", response_class=HTMLResponse)
async def home(item: Request):
    return templates.TemplateResponse(request=item, name="index.html")