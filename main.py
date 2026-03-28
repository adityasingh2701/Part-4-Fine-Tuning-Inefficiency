import time
import numpy as np

from datasets import load_dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.metrics import accuracy_score, f1_score
from peft import LoraConfig, get_peft_model


dataset = load_dataset("imdb")

train_data = dataset["train"].shuffle(seed=42).select(range(500))
test_data = dataset["test"].shuffle(seed=42).select(range(200))


tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )

train_data = train_data.map(tokenize, batched=True)
test_data = test_data.map(tokenize, batched=True)

train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds)
    }


def train_model(model, name):
    training_args = TrainingArguments(
    output_dir=f"./{name}",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1
)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=test_data,
        compute_metrics=compute_metrics
    )

    start = time.time()
    trainer.train()
    end = time.time()

    results = trainer.evaluate()

    print(f"\n===== {name} RESULTS =====")
    print("Accuracy:", results["eval_accuracy"])
    print("F1 Score:", results["eval_f1"])
    print("Training Time:", end - start)


baseline_model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

train_model(baseline_model, "baseline")


# =========================
lora_model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["query", "value"],
    lora_dropout=0.1
)

lora_model = get_peft_model(lora_model, lora_config)

train_model(lora_model, "lora")