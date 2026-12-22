import hmac, os, pathlib

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from explain import explain
from models import TfidfClassifier
from redact import redact

app = FastAPI(title="PhishGuard")
ART = pathlib.Path(os.getenv("ARTIFACT_DIR", "artifacts"))
_state = {}


def classifier():
    if "clf" not in _state:
        if os.getenv("MODEL_TYPE", "tfidf") == "distilbert":
            from models import TransformerClassifier
            _state["clf"] = TransformerClassifier(str(ART / "distilbert"))
        else:
            _state["clf"] = TfidfClassifier.load(ART / "model.joblib")
        t = ART / "threshold.txt"
        _state["thr"] = float(t.read_text()) if t.exists() else 0.5
    return _state["clf"], _state["thr"]


def require_key(x_api_key: str = Header(default="")):
    expected = os.getenv("API_KEY", "")
    if not expected or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "Invalid or missing API key")


class Email(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", dependencies=[Depends(require_key)])
def predict(email: Email):
    clf, thr = classifier()
    safe = redact(email.text)
    p = float(clf.phishing_probability([safe])[0])
    label = "phishing" if p >= thr else "legitimate"
    return {"label": label, "probability": round(p, 4), "explanation": explain(safe, label, p)}
