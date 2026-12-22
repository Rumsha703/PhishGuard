import os
from fastapi.testclient import TestClient

from data import split, synthetic
from evaluate import pick_threshold, scores
from models import TfidfClassifier, tfidf_baseline
from redact import redact

os.environ["API_KEY"] = "k"


def test_redaction():
    out = redact("mail jo@x.co.uk or call +44 7351 325551, NI AB 12 34 56 C")
    assert "jo@x.co.uk" not in out and "7351" not in out and "AB 12" not in out


def test_split_is_disjoint_and_stratified():
    tr, va, te = split(synthetic())
    assert not set(tr.text) & set(te.text)
    assert abs(tr.label.mean() - te.label.mean()) < 0.05


def test_threshold_respects_fpr_cap():
    tr, va, _ = split(synthetic())
    clf = TfidfClassifier(tfidf_baseline().fit(tr.text, tr.label))
    p = clf.phishing_probability(va.text)
    assert scores(va.label, p, pick_threshold(va.label, p))["false_positive_rate"] <= 0.03


def test_api_auth_validation_and_redaction(tmp_path, monkeypatch):
    import api
    tr, _, _ = split(synthetic())
    TfidfClassifier(tfidf_baseline().fit(tr.text, tr.label)).save(tmp_path / "model.joblib")
    monkeypatch.setattr(api, "ART", tmp_path); api._state.clear()
    c = TestClient(api.app)
    ok = {"X-API-Key": "k"}
    assert c.post("/predict", json={"text": "hi"}).status_code == 401
    assert c.post("/predict", json={"text": ""}, headers=ok).status_code == 422
    r = c.post("/predict", json={"text": "urgent verify your password jo@x.com"}, headers=ok)
    assert r.status_code == 200 and r.json()["label"] in {"phishing", "legitimate"}
