from datasets import Dataset
import pandas as pd
from transformers import AutoTokenizer,AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

test_dataset = Dataset.from_pandas(pd.read_csv("D:/Projects/bilingual-classifier/data/processed/test.csv"))

tokenizer = AutoTokenizer.from_pretrained("D:/Projects/bilingual-classifier/models/transformer")
model = AutoModelForSequenceClassification.from_pretrained("D:/Projects/bilingual-classifier/models/transformer")

def tokenize_function(examples):
    return tokenizer(examples["text"],truncation=True,max_length=64)


tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

def compute_metric(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    macro_f1 = f1_score(labels, predictions, average='macro',labels=[0, 1, 2], zero_division=0)
    accuracy = accuracy_score(labels, predictions)
    weighted_f1 = f1_score(labels, predictions, average='weighted',labels=[0, 1, 2], zero_division=0)
    per_class_f1 = f1_score( labels,predictions,labels=[0, 1, 2],average=None,zero_division=0)
    return {"macro_f1": macro_f1, "accuracy": accuracy,"weighted_f1":weighted_f1,"negative_f1":per_class_f1[0],"neutral_f1":per_class_f1[1],"positive_f1":per_class_f1[2]}

training_args = TrainingArguments(
    output_dir="./results",
    per_device_eval_batch_size=16,
    seed=0,
)

                                                                                                                 
trainer  = Trainer(
    model=model,
    args=training_args,
    eval_dataset=tokenized_test_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metric)

trainer.evaluate(eval_dataset=tokenized_test_dataset)

est_dataset = Dataset.from_pandas(pd.read_csv("/content/test.csv"))
tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)
trainer.evaluate(eval_dataset=tokenized_test_dataset)

tokenized_english_test_dataset = tokenized_test_dataset.filter(lambda example: example["language"] == "english")

tokenized_arabic_test_dataset = tokenized_test_dataset.filter(lambda example: example["language"] == "arabic")

trainer.evaluate(eval_dataset=tokenized_english_test_dataset)

trainer.evaluate(eval_dataset=tokenized_arabic_test_dataset)


# Training Loss	Validation Loss	Epoch	Macro F1	Accuracy	Weighted F1	Negative F1	Neutral F1	Positive F1
# 0.919288	0.787774	3	0.681130	0.683333	0.681130	0.731079	0.592593	0.719717

# Training Loss	Validation Loss	Epoch	Macro F1	Accuracy	Weighted F1	Negative F1	Neutral F1	Positive F1
# 0.919288	0.733544	3	0.690541	0.694253	0.690541	0.745763	0.580407	0.745455

# Training Loss	Validation Loss	Epoch	Macro F1	Accuracy	Weighted F1	Negative F1	Neutral F1	Positive F1
# 0.919288	0.842003	3	0.671534	0.672414	0.671534	0.715008	0.604240	0.695353
