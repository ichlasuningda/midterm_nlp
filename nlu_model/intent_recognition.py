import torch
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset, DatasetDict
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)

# ============================
# ====== Persiapan Data ======
# ============================

#Ambil data
file_path = 'nlu_model/data/data_intent.csv'

try:
    df = pd.read_csv(file_path)
    print("\nFile berhasil dibaca")

    text_list = df['text'].tolist()
    label_list = df['intent'].tolist()

    print(f"Jumlah data: {len(text_list)}\n")
    print(df.head())
except FileNotFoundError:
    print("\nError, file tidak ditemukan")
    exit()

#Encoder
le = LabelEncoder()
encoded_labels = le.fit_transform(label_list)

train_texts, test_texts, train_labels, test_labels = train_test_split(
    text_list, encoded_labels, test_size=0.2, random_state=42, stratify=encoded_labels
)

train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
test_dataset = Dataset.from_dict({"text": test_texts, "label": test_labels})

dataset = DatasetDict({"train": train_dataset, "test": test_dataset})
print("\nStruktur Dataset:")
print(dataset)


# =====================================
# ====== Tokenisasi dan Training ======
# =====================================

#Proses Tokenisasi
modelname = "distilbert-base-uncased"
tokenizer = DistilBertTokenizerFast.from_pretrained(modelname)

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True)

dataset_encoded = dataset.map(tokenize, batched=True)
print("\nContoh setelah tokenisasi:")
print(dataset_encoded["train"])

num_labels = len(np.unique(train_labels))
model = DistilBertForSequenceClassification.from_pretrained(
    modelname,
    num_labels=num_labels
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

output_dir = "./intent_model_skincare"
training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=5,
    per_device_train_batch_size=10,
    per_device_eval_batch_size=10,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = np.mean(predictions == labels)
    return {"Accuracy": accuracy}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset_encoded["train"],
    eval_dataset=dataset_encoded["test"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

#Memulai proses training
print("Memulai Proses Training")
trainer.train()
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
print("Proses Training Selesai")


# ====================================================
# ====== SIMPAN LABEL ENCODER KE DALAM FILE.pkl ======
# ====================================================
# Ini adalah bagian yang paling penting agar API kita bisa bekerja nanti.
with open(f'{output_dir}/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)


# =============================
# ====== Proses Prediksi ======
# =============================
loaded_model = DistilBertForSequenceClassification.from_pretrained(output_dir)
loaded_tokenizer = DistilBertTokenizerFast.from_pretrained(output_dir)
loaded_model.to(device)

def predict_intent(text):
    inputs = loaded_tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)

    with torch.no_grad():
        outputs = loaded_model(**inputs)

    predicted_class_id = torch.argmax(outputs.logits, dim=1).item()
    predicted_intent = le.inverse_transform([predicted_class_id])[0]

    return predicted_intent

#Uji Coba
test_sentences = [
    "halo selamat malam",
    "kalo buat kulit kering pake apa ya?",
    "makasih banyak infonya",
    "serum buat ngilangin flek hitam",
    "ada ga yg harganya di bawah 50 ribu?",
    "rekomendasi sunscreen dong"
]

print("Hasil Uji Coba Prediksi:")
for sentence in test_sentences:
    predicted_intent = predict_intent(sentence)
    print(f"Kalimat: {sentence}\nIntent: {predicted_intent}\n")