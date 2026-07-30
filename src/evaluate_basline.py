from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


LABELS = [0, 1, 2]

test = pd.read_csv("D:/Projects/bilingual-classifier/data/processed/test.csv")
train = pd.read_csv("D:/Projects/bilingual-classifier/data/processed/train.csv")

tfidf = TfidfVectorizer()
train_results = tfidf.fit_transform(train["text"].tolist())

test_results = tfidf.transform(test["text"].tolist())

clf = LogisticRegression(max_iter=1000, random_state=0)
clf.fit(train_results, train["label"].tolist())

test["prediction"] = clf.predict(test_results)



y_true = test["label"]
y_pred = test["prediction"]

class_names = ["Negative", "Neutral", "Positive"]
label_order = [0, 1, 2]

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=label_order
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(6, 6))

display.plot(
    cmap=plt.cm.Blues,
    ax=ax,
    values_format="d"
)

ax.set_title("Baseline test Confusion Matrix")

output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "baseline_test_confusion_matrix.png"
)

fig.savefig(
    output_path,
    bbox_inches="tight",
    dpi=300
)

plt.show()
plt.close(fig)

print(f"Confusion matrix saved to: {output_path}")
