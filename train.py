"""python train.py --data data/emails.csv --model tfidf|distilbert"""
import argparse, json, pathlib

from data import load, split, synthetic
from evaluate import pick_threshold, scores
from models import TfidfClassifier, TransformerClassifier, tfidf_baseline


def finetune(train, val, out):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              Trainer, TrainingArguments)
    name = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(name)
    enc = lambda d: Dataset.from_pandas(d[["text", "label"]].reset_index(drop=True)).map(
        lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    args = TrainingArguments(out, num_train_epochs=2, per_device_train_batch_size=16,
                             seed=42, report_to=[], save_strategy="no")
    Trainer(model=model, args=args, train_dataset=enc(train), tokenizer=tok).train()
    model.save_pretrained(out)
    tok.save_pretrained(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--model", default="tfidf", choices=["tfidf", "distilbert"])
    ap.add_argument("--smoke", action="store_true", help="toy data, pipeline check only")
    a = ap.parse_args()
    df = synthetic() if a.smoke else load(a.data)
    train, val, test = split(df)
    out = pathlib.Path("artifacts"); out.mkdir(exist_ok=True)

    base = tfidf_baseline().fit(train.text, train.label)
    base_clf = TfidfClassifier(base)
    thr_b = pick_threshold(val.label, base_clf.phishing_probability(val.text))
    results = {"n_emails": len(df), "smoke_test_only": a.smoke,
               "tfidf_baseline": scores(test.label, base_clf.phishing_probability(test.text), thr_b)}
    clf, thr = base_clf, thr_b
    if a.model == "tfidf":
        base_clf.save(out / "model.joblib")
    else:
        finetune(train, val, str(out / "distilbert"))
        clf = TransformerClassifier(str(out / "distilbert"))
        thr = pick_threshold(val.label, clf.phishing_probability(list(val.text)))
        results["distilbert"] = scores(test.label, clf.phishing_probability(list(test.text)), thr)
    results["threshold"] = thr
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "threshold.txt").write_text(str(thr))
    print(json.dumps(results, indent=2))
