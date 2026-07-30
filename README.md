# Bilingual Arabic-English Sentiment Classifier

## Project Overview

This project compares two machine-learning approaches for bilingual Arabic-English sentiment classification.

The task is to classify social-media text into one of three sentiment classes:

- Negative
- Neutral
- Positive

Both systems use the same Arabic-English dataset and the same train, validation, and test splits.

### System A: Classical Machine Learning

Text → TF-IDF → Logistic Regression → Sentiment class

### System B: Transformer

Text → XLM-RoBERTa → Classification head → Sentiment class

The objective is to compare a lightweight classical model with a multilingual transformer.

---

## Dataset

The project uses the `tweet_sentiment_multilingual` dataset provided by CardiffNLP.

The project uses two languages:

- Arabic
- English

The original training, validation, and test splits are preserved to avoid data leakage and ensure a fair comparison.

### Labels

| Label ID | Sentiment |
|---:|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

The bilingual test set contains 1,740 examples. Each sentiment class contains 580 examples, so the test set is balanced.

---

## Data Preparation

The data-preparation process:

1. Downloads the Arabic and English parts of the dataset.
2. Adds a `language` column.
3. Replaces URLs with `[URL]`.
4. Replaces usernames with `[USER]`.
5. Removes leading and trailing whitespace.
6. Combines the two languages while preserving the original splits.
7. Saves the processed data as CSV files.

Generated files:

- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`

No test examples are used during training.

---

## Repository Structure

```text
bilingual-classifier/
├── data/
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
├── models/
│   ├── baseline/
│   │   ├── tfidf_vectorizer.joblib
│   │   └── classifier.joblib
│   └── transformer/
│       ├── model files
│       └── tokenizer files
├── results/
│   ├── baseline_test_confusion_matrix.png
│   └── transformer_test_confusion_matrix.png
├── data_inspection.py
├── prepare_data.py
├── train_baseline.py
├── train_transformer.py
├── evaluate_transformer.py
├── evaluate_xlmr.py
└── README.md
```

---

## System A: TF-IDF and Logistic Regression

The classical baseline converts each text into a TF-IDF feature vector. The resulting features are passed to a Logistic Regression classifier.

### Baseline Configuration

- Feature extraction: TF-IDF
- Classifier: Logistic Regression
- Maximum iterations: 1,000
- Random seed: 0
- Number of classes: 3

The TF-IDF vectorizer is fitted on the training text only. The classifier is trained using the training features and labels. Validation and test texts are transformed with the already-fitted vectorizer.

The trained vectorizer and classifier are saved for later evaluation and inference.

---

## System B: XLM-RoBERTa

The transformer system uses `xlm-roberta-base` as its multilingual encoder. A sequence-classification head predicts one of the three sentiment labels.

### Transformer Configuration

- Base model: XLM-RoBERTa Base
- Number of classes: 3
- Maximum sequence length: 64 tokens
- Learning rate: 0.00002
- Training batch size: 16
- Evaluation batch size: 16
- Number of epochs: 3
- Weight decay: 0.01
- Random seed: 0
- Best-model metric: Macro F1

The model is evaluated after every epoch, and the checkpoint with the highest validation Macro F1 is selected. Dynamic padding is used within each batch.

---

## Evaluation Metrics

The models are compared using:

- Accuracy
- Macro F1
- Weighted F1
- Per-class F1
- Confusion matrices

Macro F1 gives equal importance to every class. Weighted F1 weights each class by its number of examples. Because the test set is balanced, Macro F1 and Weighted F1 are equal in the final results.

---

## Test Results

Both models were evaluated on the same bilingual test set.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.459 | 0.457 | 0.457 |
| XLM-RoBERTa | 0.662 | 0.659 | 0.659 |

XLM-RoBERTa improved Macro F1 by approximately 0.202, or 20.2 percentage points, compared with the classical baseline.

### Per-Class Test Results

| Model | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.513 | 0.389 | 0.468 |
| XLM-RoBERTa | 0.717 | 0.542 | 0.718 |

The transformer outperformed the baseline across all three sentiment classes. Neutral sentiment was the most difficult class for both systems.

---

## Confusion Matrices

### Baseline

![Baseline test confusion matrix](results/baseline_test_confusion_matrix.png)

The baseline correctly classified:

- 343 of 580 negative examples
- 225 of 580 neutral examples
- 231 of 580 positive examples

The baseline frequently predicted neutral and positive texts as negative.

### Transformer

![Transformer test confusion matrix](results/transformer_test_confusion_matrix.png)

The transformer correctly classified:

- 460 of 580 negative examples
- 298 of 580 neutral examples
- 394 of 580 positive examples

The transformer performed especially well on negative and positive examples. Neutral sentiment remained its main weakness.

---

## Results Discussion

XLM-RoBERTa clearly outperformed TF-IDF with Logistic Regression. The transformer can represent words using their surrounding context, while TF-IDF mainly represents a document as a collection of weighted terms.

Both systems found neutral sentiment more difficult than negative and positive sentiment. Neutral examples can contain emotional words without expressing a clearly positive or negative opinion, and some labels may be ambiguous.

---

## Transformer Validation Results

| Metric | Score |
|---|---:|
| Macro F1 | 0.681 |
| Weighted F1 | 0.681 |
| Accuracy | 0.683 |
| Negative F1 | 0.731 |
| Neutral F1 | 0.593 |
| Positive F1 | 0.720 |

The validation split was used during model development and checkpoint selection. The final comparison is based on the separate test split.

---

## Running the Project

Run the scripts in this order:

1. Run `data_inspection.py` to inspect the dataset.
2. Run `prepare_data.py` to download and prepare the data.
3. Run `train_baseline.py` to train and save the classical model.
4. Run `train_transformer.py` to fine-tune XLM-RoBERTa.
5. Run the evaluation scripts to calculate test metrics and create confusion matrices.

Both systems must use the same `test.csv` file.

---

## When the Classical Model May Be Preferable

TF-IDF with Logistic Regression may be preferable when:

- Training must be fast.
- Only CPU hardware is available.
- Low inference latency is important.
- Storage space is limited.
- Deployment must remain simple.
- Model behavior needs to be easier to inspect.

For this dataset, however, the reduction in classification quality is substantial. XLM-RoBERTa is the better choice when predictive performance is the main priority.

---

## Limitations

- The dataset mainly contains social-media text.
- Results may not generalize to reviews, news, support messages, or long documents.
- Sentiment labels can be subjective.
- Neutral sentiment is difficult to define consistently.
- Some Arabic dialects may be underrepresented.
- Social-media text can contain sarcasm, spelling variations, emojis, and missing context.
- A maximum length of 64 tokens may truncate unusually long texts.

---

## Remaining Work

The following project requirements are not yet completed:

- Manual analysis of at least 20 mistakes
- Training-time comparison
- Inference-latency comparison
- Saved-model-size comparison
- Reduced-training-data experiment
- Simple inference CLI or API

---

## Conclusion

The TF-IDF and Logistic Regression baseline achieved a test Macro F1 score of 0.457. XLM-RoBERTa achieved a test Macro F1 score of 0.659.

The transformer produced a substantial improvement across all three sentiment classes. Neutral sentiment remained the most difficult category for both systems.
