import os
import torch
import pandas as pd
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split

def train_model():
    print("Loading IMDB dataset...")
    # Load a small subset for demonstration purposes (you can increase this for full training)
    dataset = load_dataset("imdb", split="train[:1000]") # Using 1000 samples for quick demo
    test_dataset = load_dataset("imdb", split="test[:200]")

    model_name = "bert-base-uncased"
    tokenizer = BertTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    print("Tokenizing data...")
    tokenized_train = dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    print("Loading BERT model...")
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=1,
        weight_decay=0.01,
        save_strategy="no"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
    )

    print("Starting training (this might take a while on CPU)...")
    trainer.train()

    # Save the model and tokenizer
    print("Saving model...")
    if not os.path.exists("model"):
        os.makedirs("model")
    
    model.save_pretrained("./model")
    tokenizer.save_pretrained("./model")
    print("Model saved to ./model")

if __name__ == "__main__":
    train_model()
