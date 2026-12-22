# PhishGuard: phishing email detection API

Classifies emails as phishing or legitimate, serves the model through a secured FastAPI service and explains each alert in plain language. A TF-IDF + logistic regression baseline is compared with a fine-tuned DistilBERT model.

## Features
- Stratified, seeded 70/15/15 split; the decision threshold is tuned on the validation set to keep the false-positive rate at or below 3%
- FastAPI service with API-key authentication, input validation (1 to 20,000 characters) and PII redaction (emails, phone numbers, card and NI numbers) applied before any text is processed further
- Plain-language explanations: rule-based by default; an optional LLM layer (set `ANTHROPIC_API_KEY`) that only receives redacted text

## Data
Use a labelled email dataset you are licensed to use (columns `text`, `label`; 1 = phishing). Save it as `data/emails.csv`. Data is not committed. Dataset used: **[name, source, size, licence]**.

## Run
    pip install -r requirements.txt
    python train.py --data data/emails.csv --model tfidf
    API_KEY=choose-a-secret uvicorn api:app
    curl -X POST localhost:8000/predict -H "X-API-Key: choose-a-secret" \
         -H "Content-Type: application/json" -d '{"text": "Verify your password now"}'
    python latency.py     # p50/p95 latency
    python update_readme.py   # fills the results table below from artifacts/results.json
    python -m pytest
For DistilBERT: `pip install -r requirements-transformer.txt`, then `python train.py --data data/emails.csv --model distilbert` and run the API with `MODEL_TYPE=distilbert`.

## Results (held-out test set)
| Model | F1 | False-positive rate |
|---|---|---|
| TF-IDF baseline | | |
| DistilBERT | | |

Run `python update_readme.py` after training to fill the table from `artifacts/results.json`. Latency (in-process, excludes network, hardware: **[CPU/GPU]**): p95 **[ms]**.

## Limitations
Results depend on the dataset and may not transfer to other organisations' email. Redaction is pattern-based and can miss personal data. Not a replacement for a production email security gateway.
