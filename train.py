# train.py
from transformers import pipeline
import time
import json
import os

print("=" * 55)
print("  BERT Quantization Project - Loading Model")
print("=" * 55)

print("\n[1/3] Downloading DistilBERT from Hugging Face...")
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)
print("      Done!")

reviews = [
    "This movie was absolutely fantastic, I loved every minute!",
    "Terrible film, complete waste of time and money.",
    "The acting was great but the plot was confusing.",
    "One of the best movies I have seen in years.",
    "I fell asleep halfway through, so boring.",
    "A masterpiece of modern cinema.",
    "Disappointing. The trailer was better than the movie.",
    "Surprisingly good! Exceeded all my expectations.",
]

print("\n[2/3] Testing on movie reviews...")
start = time.time()
results = classifier(reviews)
elapsed = (time.time() - start) * 1000

for review, result in zip(reviews, results):
    short = review[:48]
    conf = round(result["score"] * 100, 1)
    print(f"  {short:<50} {result['label']:<12} {conf}%")

print("\n[3/3] Saving baseline results...")
os.makedirs("results", exist_ok=True)

rows = []
for r, res in zip(reviews, results):
    row = {
        "review": r,
        "label": res["label"],
        "confidence": round(res["score"] * 100, 1)
    }
    rows.append(row)

baseline = {
    "model": "distilbert-base-uncased-finetuned-sst-2-english",
    "precision": "float32 (full)",
    "speed_ms": round(elapsed, 1),
    "results": rows
}

with open("results/baseline.json", "w") as f:
    json.dump(baseline, f, indent=2)

print(f"      Speed: {elapsed:.1f}ms for {len(reviews)} reviews")
print("\nDone! Now run: python quantize.py")