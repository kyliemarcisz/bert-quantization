import torch
import time
import json
import os
from transformers import AutoModelForSequenceClassification, AutoTokenizer

print("BERT Quantization Project - Quantizing")

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

print("\n[1/4] Loading full precision model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()
print("Done!")

print("\n[2/4] Applying dynamic quantization...")
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)
print("Done!")

print("\n[3/4] Comparing model sizes...")
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/model_full.pt")
torch.save(quantized_model.state_dict(), "models/model_quantized.pt")

full_size = os.path.getsize("models/model_full.pt") / (1024 * 1024)
quant_size = os.path.getsize("models/model_quantized.pt") / (1024 * 1024)

print(f"Full model:      {full_size:.1f} MB")
print(f"Quantized model: {quant_size:.1f} MB")
print(f"Size reduction:  {full_size/quant_size:.1f}x smaller")

print("\n[4/4] Benchmarking speed...")

reviews = [
    "This movie was absolutely fantastic!",
    "Terrible film, complete waste of time.",
    "The acting was great but plot was confusing.",
    "One of the best movies I have seen.",
    "I fell asleep halfway through.",
    "A masterpiece of modern cinema.",
    "Disappointing. Trailer was better.",
    "Surprisingly good! Exceeded expectations.",
]

def run_inference(mdl, reviews):
    inputs = tokenizer(reviews, padding=True, truncation=True, return_tensors="pt")
    times = []
    for _ in range(5):
        start = time.time()
        with torch.no_grad():
            outputs = mdl(**inputs)
        times.append(time.time() - start)
    avg_ms = (sum(times) / len(times)) * 1000
    preds = outputs.logits.argmax(dim=-1).tolist()
    labels = ["NEGATIVE" if p == 0 else "POSITIVE" for p in preds]
    return avg_ms, labels

full_speed, full_labels = run_inference(model, reviews)
quant_speed, quant_labels = run_inference(quantized_model, reviews)

speedup = full_speed / quant_speed
matches = sum(f == q for f, q in zip(full_labels, quant_labels))
agreement = matches / len(reviews) * 100

print(f"Full model:      {full_speed:.1f}ms")
print(f"Quantized model: {quant_speed:.1f}ms")
print(f"Speedup:         {speedup:.2f}x faster")
print(f"Agreement:       {agreement:.0f}%")

results = {
    "full": {
        "size_mb": round(full_size, 1),
        "speed_ms": round(full_speed, 1),
        "labels": full_labels
    },
    "quantized": {
        "size_mb": round(quant_size, 1),
        "speed_ms": round(quant_speed, 1),
        "labels": quant_labels
    },
    "speedup": round(speedup, 2),
    "label_agreement_pct": round(agreement, 1)
}

with open("results/comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nDone! Now run: python compare.py")