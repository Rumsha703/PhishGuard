import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def tfidf_baseline(seed=42):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))


class TfidfClassifier:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def phishing_probability(self, texts):
        return self.pipeline.predict_proba(list(texts))[:, 1]

    def save(self, path):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path):
        return cls(joblib.load(path))


class TransformerClassifier:
    """Fine-tuned DistilBERT. Needs: pip install -r requirements-transformer.txt"""

    def __init__(self, directory):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(directory)
        self.model = AutoModelForSequenceClassification.from_pretrained(directory).eval()

    def phishing_probability(self, texts):
        out = []
        for i in range(0, len(texts), 32):
            batch = self.tok(list(texts[i:i + 32]), truncation=True, max_length=256,
                             padding=True, return_tensors="pt")
            with self.torch.no_grad():
                out.append(self.torch.softmax(self.model(**batch).logits, -1)[:, 1].numpy())
        return np.concatenate(out)
