# compare.py
# Load the saved results and print a clean summary table.
# This is what you'll screenshot for your README!

import json

print("=" * 55)
print("  BERT Quantization Project — Results")
print("=" * 55)

# ── Load results ─────────────────────────────────────
with open("results/comparison.json") as f:
    data = json.load(f)

full = data["full"]
quant = data["quantized"]

# ── Print summary table ───────────────────────────────
print(f"""
┌─────────────────────┬───────────────┬───────────────┐
│                     │  Full (fp32)  │   Quantized   │
├─────────────────────┼───────────────┼───────────────┤
│ Size                │ {full['size_mb']:>8.1f} MB   │ {quant['size_mb']:>8.1f} MB   │
│ Speed               │ {full['speed_ms']:>8.1f} ms   │ {quant['speed_ms']:>8.1f} ms   │
│ Speedup             │          1.0x │ {data['speedup']:>8.2f}x   │
│ Label agreement     │        100.0% │ {data['label_agreement_pct']:>8.1f}%   │
└─────────────────────┴───────────────┴───────────────┘
""")

# ── Print per-review comparison ───────────────────────
reviews = [
    "Absolutely fantastic, loved every minute!",
    "Terrible film, waste of time and money.",
    "Great acting but confusing plot.",
    "One of the best movies in years.",
    "Fell asleep halfway through.",
    "A masterpiece of modern cinema.",
    "Disappointing. Trailer was better.",
    "Surprisingly good! Exceeded expectations.",
]

print(f"  {'Review':<42} {'Full':<12} {'Quantized'}")
print("  " + "-" * 70)
for review, fl, ql in zip(reviews, full["labels"], quant["labels"]):
    match = "✓" if fl == ql else "✗"
    print(f"  {review:<42} {fl:<12} {ql:<12} {match}")

print(f"\n💡 Key insight: {data['speedup']}x faster with {data['label_agreement_pct']}% agreement —")
print("   that's real-world quantization working exactly as intended!")
print("\n✅ All done! Screenshot this and add it to your README.")