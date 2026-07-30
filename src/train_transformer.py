import pandas as pd
from transformers import AutoTokenizer,AutoModelForSequenceClassification, DataCollatorWithPadding,TrainingArguments,Trainer
from datasets import Dataset
import numpy as np
from sklearn.metrics import f1_score,accuracy_score



train = Dataset.from_pandas(pd.read_csv("D:/Projects/bilingual-classifier/data/processed/train.csv"))
validation = Dataset.from_pandas(pd.read_csv("D:/Projects/bilingual-classifier/data/processed/validation.csv"))

checkpoint = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

def tokenize_function(examples):
    return tokenizer(examples["text"],truncation=True,max_length=64)

tokenized_train_examples = train.map(tokenize_function, batched=True)

length = []
for i in range(len(tokenized_train_examples)):
    length.append(len(tokenized_train_examples[i]["input_ids"]))
    
average = np.array(length).mean()
median = median = np.median(length)
percentile_95 = np.percentile(length, 95)
percentile_99 = np.percentile(length, 99)
maximum_length = np.array(length).max()

# print(f"Average length train: {average}")
# print(f"Median length train: {median}")
# print(f"95th percentile length train: {percentile_95}")
# print(f"99th percentile length train: {percentile_99}")
# print(f"Maximum length train: {maximum_length}")

tokenized_validation_examples = validation.map(tokenize_function, batched=True)

length = []
for i in range(len(tokenized_validation_examples)):
    length.append(len(tokenized_validation_examples[i]["input_ids"]))
    
average = np.array(length).mean()
median = median = np.median(length)
percentile_95 = np.percentile(length, 95)
percentile_99 = np.percentile(length, 99)
maximum_length = np.array(length).max()

# print(f"Average length validation: {average}")
# print(f"Median length validation: {median}")        
# print(f"95th percentile length validation: {percentile_95}")
# print(f"99th percentile length validation: {percentile_99}")
# print(f"Maximum length validation: {maximum_length}")

tokenized_train_examples = train.map(tokenize_function, batched=True)

tokenized_validation_examples = validation.map(tokenize_function, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=3)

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
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    seed=0,
    save_total_limit=2
)

                                                                                                                 
trainer  = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_examples,
    eval_dataset=tokenized_validation_examples,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metric)

trainer.train()

