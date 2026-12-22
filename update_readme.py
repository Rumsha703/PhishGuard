"""Fill the README results table from artifacts/results.json."""
import json, re

r = json.load(open("artifacts/results.json"))
rows = [("TF-IDF baseline", r["tfidf_baseline"])]
if "distilbert" in r:
    rows.append(("DistilBERT", r["distilbert"]))
table = "| Model | F1 | False-positive rate |\n|---|---|---|\n" + "\n".join(
    f"| {n} | {s['f1']:.3f} | {s['false_positive_rate']:.1%} |" for n, s in rows)
text = open("README.md").read()
new = re.sub(r"\| Model \| F1.*?\n\n", table + "\n\n", text, count=1, flags=re.S)
open("README.md", "w").write(new)
print(table)
