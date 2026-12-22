import pandas as pd
from sklearn.model_selection import train_test_split


def load(path):
    """CSV with columns `text` and `label` (1 = phishing, 0 = legitimate)."""
    df = pd.read_csv(path).dropna(subset=["text", "label"]).drop_duplicates("text")
    df["label"] = df["label"].astype(int)
    if set(df.label) != {0, 1}:
        raise ValueError("label must contain both 0 and 1")
    return df


def split(df, seed=42):
    """Stratified 70/15/15 train/validation/test split."""
    train, rest = train_test_split(df, test_size=0.3, stratify=df.label, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=seed)
    return train, val, test


def synthetic(n=600, seed=0):
    """Toy data for smoke tests only. Never report results from it."""
    import random
    r = random.Random(seed)
    bad = ["urgent verify your account password now", "click the link to claim your prize",
           "your invoice is overdue pay immediately", "security alert confirm your login"]
    good = ["minutes from the project meeting attached", "lunch on thursday with the team",
            "please review the draft report by friday", "thanks for your help yesterday"]
    rows = [(r.choice(bad if y else good) + f" ref{i}", y)
            for i, y in ((i, i % 2) for i in range(n))]
    return pd.DataFrame(rows, columns=["text", "label"])
