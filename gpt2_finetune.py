import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling

MODEL_NAME = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

df = pd.read_csv("enron_spam_data.csv")

# Keep only ham emails
df = df[df["Spam/Ham"].str.lower() == "ham"]

df = df.sample(n=5000, random_state=42)# subset for faster training

# Combine subject + message
df["text"] = df["Subject"].fillna("") + "\n\n" + df["Message"].fillna("")


# Keep only the text column
df = df[["text"]]

# Convert to Dataset
dataset = Dataset.from_pandas(df)

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=128
    )

tokenized_dataset = dataset.map(
    tokenize,
    batched=True,
    remove_columns=dataset.column_names
)

# Model and Training Setup

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

training_args = TrainingArguments(
    output_dir="./distilgpt2_smart_compose_finetuned",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    num_train_epochs=2,
    logging_steps=100,
    save_steps=1000,
    save_total_limit=2,
    fp16=False,
    report_to="none"
)

# trainer instantiation and training
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

trainer.train()
