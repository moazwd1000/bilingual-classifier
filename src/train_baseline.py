from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.metrics import f1_score
import joblib
import numpy as np

LABELS = [0, 1, 2]


def calculate_f1_metrics(y_true, y_pred):
    per_class = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average=None,
        zero_division=0,
    )

    macro = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    return {
        "Negative F1": per_class[0],
        "Neutral F1": per_class[1],
        "Positive F1": per_class[2],
        "Macro-F1": macro,
    }


train = pd.read_csv("D:/Projects/bilingual-classifier/data/processed/train.csv")
validation = pd.read_csv("D:/Projects/bilingual-classifier/data/processed/validation.csv")

print(train.shape)
print(validation.shape)
print(validation.tail())

tfidf = TfidfVectorizer()

train_results = tfidf.fit_transform(train["text"].tolist())
validation_results = tfidf.transform(validation["text"].tolist())

clf = LogisticRegression(max_iter=1000, random_state=0)
clf.fit(train_results, train["label"].tolist())

validation["prediction"] = clf.predict(validation_results)





results = []

# 1. All Arabic and English validation rows pooled
results.append({
    "Group": "Pooled",
    **calculate_f1_metrics(
        validation["label"],
        validation["prediction"],
    ),
})

# 2. Arabic validation rows only
arabic = validation[validation["language"] == "arabic"]

results.append({
    "Group": "Arabic",
    **calculate_f1_metrics(
        arabic["label"],
        arabic["prediction"],
    ),
})

# 3. English validation rows only
english = validation[validation["language"] == "english"]

results.append({
    "Group": "English",
    **calculate_f1_metrics(
        english["label"],
        english["prediction"],
    ),
})

results_df = pd.DataFrame(results)

results_df.to_csv(
    r"D:\Projects\bilingual-classifier\results\predictions\confusion_matrices\validation_metrics_baseline.csv",
    index=False,
)



joblib.dump(
    tfidf,
    r"D:\Projects\bilingual-classifier\models\baseline\tfidf_vectorizer.joblib",
)

joblib.dump(
    clf,
    r"D:\Projects\bilingual-classifier\models\baseline\classifier.joblib",
)


sample_texts = validation["text"].head(10)

loaded_vectorizer = joblib.load(
    r"D:\Projects\bilingual-classifier\models\baseline\tfidf_vectorizer.joblib"
)

loaded_classifier = joblib.load(
    r"D:\Projects\bilingual-classifier\models\baseline\classifier.joblib"
)

original_features = tfidf.transform(sample_texts)
original_predictions = clf.predict(original_features)

loaded_features = loaded_vectorizer.transform(sample_texts)
loaded_predictions = loaded_classifier.predict(loaded_features)


assert np.array_equal(
    original_predictions,
    loaded_predictions,
), "Reloaded model predictions do not match the original predictions."

print("Reload test passed: predictions match.")
print(len(tfidf.vocabulary_))