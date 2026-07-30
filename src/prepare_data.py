from datasets import ClassLabel, Features, Value, load_dataset
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
processed_dir = project_root / "data" / "processed"

processed_dir.mkdir(parents=True, exist_ok=True)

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

ds_english_train = ds_english["train"].to_pandas()
ds_english_test = ds_english["test"].to_pandas()        
ds_english_validation = ds_english["validation"].to_pandas()

ds_english_train["language"] = "english"
ds_english_test["language"] = "english"     
ds_english_validation["language"] = "english"

ds_arabic_train["text"] = ds_arabic_train["text"].str.replace(r"https?://\S+","[URL]", regex=True)
ds_arabic_test["text"] = ds_arabic_test["text"].str.replace(r"https?://\S+","[URL]", regex=True)    
ds_arabic_validation["text"] = ds_arabic_validation["text"].str.replace(r"https?://\S+","[URL]", regex=True)

ds_english_train["text"] = ds_english_train["text"].str.replace(r"https?://\S+","[URL]", regex=True)
ds_english_test["text"] = ds_english_test["text"].str.replace(r"https?://\S+","[URL]", regex=True)
ds_english_validation["text"] = ds_english_validation["text"].str.replace(r"https?://\S+","[URL]", regex=True)


ds_arabic_train["text"] = ds_arabic_train["text"].str.replace(r"@\w+","[USER]", regex=True)
ds_arabic_test["text"] = ds_arabic_test["text"].str.replace(r"@\w+","[USER]", regex=True)
ds_arabic_validation["text"] = ds_arabic_validation["text"].str.replace(r"@\w+","[USER]", regex=True)

ds_english_train["text"] = ds_english_train["text"].str.replace(r"@\w+","[USER]", regex=True)
ds_english_test["text"] = ds_english_test["text"].str.replace(r"@\w+","[USER]", regex=True)
ds_english_validation["text"] = ds_english_validation["text"].str.replace(r"@\w+","[USER]", regex=True)


ds_arabic_train["text"] = ds_arabic_train["text"].str.strip()
ds_arabic_test["text"] = ds_arabic_test["text"].str.strip()     
ds_arabic_validation["text"] = ds_arabic_validation["text"].str.strip()


ds_english_train["text"]  = ds_english_train["text"].str.strip() 
ds_english_test["text"] = ds_english_test["text"].str.strip() 
ds_english_validation["text"] = ds_english_validation["text"].str.strip() 



train = pd.concat([ds_arabic_train, ds_english_train], ignore_index=True)
test = pd.concat([ds_arabic_test, ds_english_test], ignore_index=True)
validation = pd.concat([ds_arabic_validation, ds_english_validation], ignore_index=True)



train.to_csv(processed_dir / "train.csv", index=False)
test.to_csv(processed_dir / "test.csv", index=False)
validation.to_csv(processed_dir / "validation.csv", index=False)

print(f"Files saved to: {processed_dir}")

print("Data preparation completed. Train, test, and validation datasets saved to 'data/processed/' directory.")