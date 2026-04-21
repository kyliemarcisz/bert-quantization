\# 🤖 BERT Quantization — Real NLP Model Compression



A hands-on project applying \*\*dynamic quantization\*\* to DistilBERT,

a real production NLP model from Hugging Face. Compresses the model

from float32 to int8 and benchmarks the size, speed, and accuracy tradeoff.



\## What is Dynamic Quantization?



Unlike naive casting (which breaks the model), dynamic quantization:

\- Keeps weights stored as int8 (4x smaller)

\- Converts values to int8 on the fly during inference

\- Requires no retraining

\- Is used in production by companies like Meta and Google



\## Project Structure

bert-quantization/

├── train.py       # Load DistilBERT and test on movie reviews

├── quantize.py    # Apply dynamic quantization and benchmark

├── compare.py     # Print results table

└── results/       # Auto-generated JSON results



\## Quickstart



```bash

pip install torch transformers datasets

python train.py

python quantize.py

python compare.py

```



\## Results



\_(Run the project and paste your screenshot here!)\_



\## What I Learned



\- How to load and use pretrained models from Hugging Face

\- What dynamic quantization is and how it differs from naive casting

\- How to benchmark ML models for size, speed, and accuracy

\- Why int8 quantization is used in production AI systems



\## Tech Stack



\- PyTorch — dynamic quantization engine

\- Hugging Face Transformers — pretrained DistilBERT model

\- Python — benchmarking and results

