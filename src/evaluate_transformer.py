import pandas as pd
from transformers import AutoTokenizer,AutoModelForSequenceClassification, DataCollatorWithPadding,TrainingArguments,Trainer
from datasets import Dataset
import numpy as np
from sklearn.metrics import f1_score,accuracy_score


validation_dataset = Dataset.from_pandas(pd.read_csv("D:/Projects/bilingual-classifier/data/processed/validation.csv"),preserve_index=False)

tokenizer = AutoTokenizer.from_pretrained("D:/Projects/bilingual-classifier/models/transformer")
model = AutoModelForSequenceClassification.from_pretrained("D:/Projects/bilingual-classifier/models/transformer")


def tokenize_function(examples):
    return tokenizer(examples["text"],truncation=True,max_length=64)

tokenized_validation_dataset = validation_dataset.map(tokenize_function, batched=True)

# print("Model loaded successfully.")
# print("Number of labels:", model.config.num_labels)
# print("Dataset columns:", tokenized_validation_dataset.column_names)
# print(tokenized_validation_dataset[0])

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
    eval_dataset=tokenized_validation_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metric)

trainer.evaluate(eval_dataset=tokenized_validation_dataset)

# {'eval_loss': 0.7172992825508118,
#  'eval_macro_f1': 0.6916767883347176,
#  'eval_accuracy': 0.6975308641975309,
#  'eval_weighted_f1': 0.6916767883347176,
#  'eval_negative_f1': 0.7564102564102564,
#  'eval_neutral_f1': 0.5663265306122449,
#  'eval_positive_f1': 0.7522935779816514}

# per language evaluation

tokenized_english_validation_dataset = tokenized_validation_dataset.filter(lambda example: example["language"] == "english")

tokenized_arabic_validation_dataset = tokenized_validation_dataset.filter(lambda example: example["language"] == "arabic")

trainer.evaluate(eval_dataset=tokenized_english_validation_dataset)

trainer.evaluate(eval_dataset=tokenized_arabic_validation_dataset)

# Training Loss	Validation Loss	Epoch	Macro F1	Accuracy	Weighted F1	Negative F1	Neutral F1	Positive F1
# 0.919288	0.694707	3	0.700649	0.706790	0.700649	0.747899	0.567010	0.78703

# {'eval_loss': 0.739891529083252,
#  'eval_macro_f1': 0.683018591714244,
#  'eval_accuracy': 0.6882716049382716,
#  'eval_weighted_f1': 0.6830185917142438,
#  'eval_negative_f1': 0.7652173913043478,
#  'eval_neutral_f1': 0.5656565656565656,
#  'eval_positive_f1': 0.7181818181818181}


import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

prediction_output = trainer.predict(validation_dataset)


logits = prediction_output.predictions
y_true_indices = prediction_output.label_ids

y_pred_indices = np.argmax(logits, axis=-1)

class_names = ["Negative", "Neutral", "Positive"]
label_ids_order = [0, 1, 2] 

cm = confusion_matrix(y_true_indices, y_pred_indices, labels=label_ids_order)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d")
ax.set_title("Transformer Validation Confusion Matrix")

# 7. Ensure the output directory exists and save the file
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "transformer_validation_confusion_matrix.png")
plt.savefig(output_path, bbox_inches="tight", dpi=300)
plt.close()

print(f"Validation confusion matrix successfully saved to: {output_path}")