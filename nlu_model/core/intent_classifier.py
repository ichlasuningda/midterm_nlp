import torch
import pickle
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

class IntentClassifier:
    def __init__(self, model_dir: str):
        print("Memuat model Intent Classifier...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.model.to(self.device)
        with open(f'{model_dir}/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)
        print("Model Intent Classifier berhasil dimuat.")

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        confidence, predicted_class_id = torch.max(probabilities, dim=1)
        predicted_intent = self.label_encoder.inverse_transform([predicted_class_id.item()])
        return {"name": predicted_intent, "confidence": confidence.item()}