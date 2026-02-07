from flask import Flask, render_template, request, jsonify
import torch
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
import os

app = Flask(__name__)

# Load model and tokenizer
MODEL_PATH = "./model"

if os.path.exists(MODEL_PATH):
    print("Loading fine-tuned model...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)
else:
    print("Fine-tuned model not found. Loading specialized BERT IMDB model for high accuracy...")
    # Using a model specifically fine-tuned on IMDB for better accuracy
    sentiment_pipeline = pipeline("sentiment-analysis", model="textattack/bert-base-uncased-imdb")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    review = data.get("review", "")
    
    if not review:
        return jsonify({"error": "No review provided"}), 400
    
    # Perform prediction
    results = sentiment_pipeline(review)
    prediction = results[0]
    
    # Map model output to user-friendly labels if using fallback model
    # nlptown model gives 1-5 stars. We'll map it to Pos/Neg.
    label = prediction['label']
    score = prediction['score']
    
    # Mapping for specialized IMDB model
    if label.lower() == 'label_1' or label.lower() == 'pos':
        sentiment = "POSITIVE"
    elif label.lower() == 'label_0' or label.lower() == 'neg':
        sentiment = "NEGATIVE"
    else:
        # Fallback for star-based models if still using one
        if 'star' in label.lower():
            stars = int(label.split()[0])
            sentiment = "POSITIVE" if stars >= 3 else "NEGATIVE"
        else:
            sentiment = label
        
    return jsonify({
        "sentiment": sentiment,
        "confidence": round(score * 100, 2),
        "original_label": label
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
