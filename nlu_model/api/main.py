import sys, os
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.append(os.getcwd())
from nlu_model.core.intent_classifier import IntentClassifier
from nlu_model.core.entity_recognizer import EntityRecognizer

app = FastAPI()
intent_classifier = IntentClassifier(model_dir="./intent_model_skincare")
entity_recognizer = EntityRecognizer()

class NLURequest(BaseModel): text: str

@app.post("/parse")
async def parse_message(request: NLURequest):
    text = request.text
    return {"text": text, "intent": intent_classifier.predict(text), "entities": entity_recognizer.recognize(text)}