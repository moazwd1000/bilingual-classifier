from datasets import ClassLabel, Features, Value, load_dataset
import pandas as pd

FEATURES = Features(
    {
        "text": Value("string"),
        "label": ClassLabel(
            names=["negative", "neutral", "positive"]
        ),
    }
)


def load_language(language: str):
    base_path = (
        "hf://datasets/cardiffnlp/"
        f"tweet_sentiment_multilingual/data/{language}"
    )

    return load_dataset(
        "json",
        data_files={
            "train": f"{base_path}/train.jsonl",
            "validation": f"{base_path}/validation.jsonl",
            "test": f"{base_path}/test.jsonl",
        },
        features=FEATURES,
    )


ds_arabic = load_language("arabic")
ds_english = load_language("english")


    
ds_arabic_train = ds_arabic["train"].to_pandas()
ds_arabic_test = ds_arabic["test"].to_pandas()
ds_arabic_validation = ds_arabic["validation"].to_pandas()

ds_arabic_train["language"] = "arabic"
ds_arabic_test["language"] = "arabic"
ds_arabic_validation["language"] = "arabic"

ds_arabic_train["split"] = "train"
ds_arabic_test["split"] = "test"
ds_arabic_validation["split"] = "validation"


ds_english_train = ds_english["train"].to_pandas()
ds_english_test = ds_english["test"].to_pandas()
ds_english_validation = ds_english["validation"].to_pandas()

ds_english_train["language"] = "english"
ds_english_test["language"] = "english"
ds_english_validation["language"] = "english"


ds_english_train["split"] = "train"
ds_english_test["split"] = "test"
ds_english_validation["split"] = "validation"

complete_dataset = pd.concat([ds_arabic_train, ds_arabic_test, ds_arabic_validation, ds_english_train, ds_english_test, ds_english_validation], ignore_index=True)

print("shape:", complete_dataset.shape)
print("columns:", complete_dataset.columns.tolist())
print(complete_dataset.tail())
print(complete_dataset["language"].unique())
print(complete_dataset["split"].unique())
print(complete_dataset["label"].unique())
print("\nRows per language and split:")
print(complete_dataset.groupby(["language", "split"]).size())


row_counts_table = (
    complete_dataset
    .groupby(["split", "language"])
    .size()
    .unstack()
)

print(row_counts_table)

language_totals = complete_dataset.groupby("language").size()
print(language_totals)

print("Overall total:", len(complete_dataset))


table = (
    complete_dataset
    .groupby(["split", "language","label"])
    .size()
    .unstack()
)
print(table)


null_table = (
    complete_dataset["text"].isna().groupby([complete_dataset["split"], complete_dataset["language"]]).sum().unstack()
)
print(null_table)

empty_table = (
    complete_dataset["text"].str.strip() == ""
).groupby([complete_dataset["split"], complete_dataset["language"]]).sum().unstack()
print(empty_table)

missing_labels = complete_dataset["label"].isna().groupby([complete_dataset["split"], complete_dataset["language"]]).sum().unstack()
print(missing_labels)

invalid_label = (complete_dataset["label"].isin([0,1,2]) == False).groupby([complete_dataset["split"], complete_dataset["language"]]).sum().unstack()
print(invalid_label)

duplicate = complete_dataset["text"].groupby([complete_dataset["split"], complete_dataset["language"]]).apply(lambda x: x.duplicated().sum()).unstack()
duplicate2 = complete_dataset.groupby([complete_dataset["split"], complete_dataset["language"]])["text"].apply(lambda x: x.value_counts().gt(1).sum())
duplicate3 = complete_dataset.groupby("text")["label"].nunique().gt(1).sum()
print("blah")
print(duplicate)
print(duplicate2)
print(duplicate3)


english_set = complete_dataset[complete_dataset["language"] == "english"]

train_english_set = set(english_set[english_set["split"] == "train"]["text"])
test_english_set = set(english_set[english_set["split"] == "test"]["text"])
validation_english_set = set(english_set[english_set["split"] == "validation"]["text"])

train_english_validation_overlap = train_english_set & validation_english_set
train_english_test_overlap = train_english_set & test_english_set
validation_english_test_overlap = validation_english_set & test_english_set

print("Train-validation overlap:", len(train_english_validation_overlap))
print("Train-test overlap:", len(train_english_test_overlap))
print("Validation-test overlap:", len(validation_english_test_overlap))

arabic_set = complete_dataset[complete_dataset["language"] == "arabic"]

train_arabic_set = set(arabic_set[arabic_set["split"] == "train"]["text"])
test_arabic_set = set(arabic_set[arabic_set["split"] == "test"]["text"])
validation_arabic_set = set(arabic_set[arabic_set["split"] == "validation"]["text"])

train_arabic_validation_overlap = train_arabic_set & validation_arabic_set
train_arabic_test_overlap = train_arabic_set & test_arabic_set
validation_arabic_test_overlap = validation_arabic_set & test_arabic_set

print("Train-validation overlap:", len(train_arabic_validation_overlap))
print("Train-test overlap:", len(train_arabic_test_overlap))
print("Validation-test overlap:", len(validation_arabic_test_overlap))



copy_of_complete_dataset = complete_dataset.copy()

copy_of_complete_dataset["normalized_text"] = copy_of_complete_dataset["text"].str.lower()

copy_of_complete_dataset["normalized_text"] = copy_of_complete_dataset["normalized_text"].str.replace(r"https?://\S+", "", regex=True)

copy_of_complete_dataset["normalized_text"] = copy_of_complete_dataset["normalized_text"].str.replace(r"@\w+", "", regex=True)

copy_of_complete_dataset["normalized_text"] = copy_of_complete_dataset["normalized_text"].str.strip()




print("Normalized text column added to the dataset.")
english_set = copy_of_complete_dataset[copy_of_complete_dataset["language"] == "english"]

train_english_set = set(english_set[english_set["split"] == "train"]["normalized_text"])
test_english_set = set(english_set[english_set["split"] == "test"]["normalized_text"])
validation_english_set = set(english_set[english_set["split"] == "validation"]["normalized_text"])

train_english_validation_overlap = train_english_set & validation_english_set
train_english_test_overlap = train_english_set & test_english_set
validation_english_test_overlap = validation_english_set & test_english_set

print("Train-validation overlap:", len(train_english_validation_overlap))
print("Train-test overlap:", len(train_english_test_overlap))
print("Validation-test overlap:", len(validation_english_test_overlap))

arabic_set = copy_of_complete_dataset[copy_of_complete_dataset["language"] == "arabic"]

train_arabic_set = set(arabic_set[arabic_set["split"] == "train"]["normalized_text"])
test_arabic_set = set(arabic_set[arabic_set["split"] == "test"]["normalized_text"])
validation_arabic_set = set(arabic_set[arabic_set["split"] == "validation"]["normalized_text"])

train_arabic_validation_overlap = train_arabic_set & validation_arabic_set
train_arabic_test_overlap = train_arabic_set & test_arabic_set
validation_arabic_test_overlap = validation_arabic_set & test_arabic_set

print("Train-validation overlap:", len(train_arabic_validation_overlap))
print("Train-test overlap:", len(train_arabic_test_overlap))
print("Validation-test overlap:", len(validation_arabic_test_overlap))

