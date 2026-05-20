# =========================================================
# Fine-Tuning causal LM de Qwen2.5-0.5B
# para tráfico HTTP limpio
#
# Requisitos:
#
# pip install transformers datasets accelerate torch
#
# Dataset:
#
# clean_train.txt
#
# Una request por línea:
#
# GET /products?id=5
# GET /search?q=phone
# POST /login
#
# =========================================================

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

import torch

# =========================================================
# 1. MODELO BASE
# =========================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

# =========================================================
# 2. TOKENIZER
# =========================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

# =========================================================
# 3. TOKENS ESPECIALIZADOS
# =========================================================

new_tokens = [

    "../",
    "..%2f",
    "%2e%2e",

    "<script>",
    "</script>",

    "UNION",
    "SELECT",
    "DROP",
    "WHERE",

    "--",
    "/*",
    "*/",

    "onerror",
    "document.cookie"
]

tokenizer.add_tokens(new_tokens)

# =========================================================
# 4. MODELO
# =========================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

# MUY IMPORTANTE:
# ampliar embeddings tras añadir tokens

model.resize_token_embeddings(
    len(tokenizer)
)

# =========================================================
# 5. DATASET
# =========================================================

dataset = load_dataset(
    "text",
    data_files={
        "train": "clean_train.txt"
    }
)

# =========================================================
# 6. TOKENIZACIÓN
# =========================================================

MAX_LENGTH = 128

def tokenize_function(example):

    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

# =========================================================
# 7. DATA COLLATOR
# =========================================================
#
# mlm=False => causal LM
#
# Aprende:
#
# tokens anteriores -> siguiente token
#
# =========================================================

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# =========================================================
# 8. TRAINING ARGUMENTS
# =========================================================

training_args = TrainingArguments(

    output_dir="./qwen-clean",

    overwrite_output_dir=True,

    num_train_epochs=1,

    per_device_train_batch_size=4,

    learning_rate=2e-5,

    weight_decay=0.01,

    logging_steps=100,

    save_steps=1000,

    save_total_limit=2,

    fp16=True,

    report_to="none"
)

# =========================================================
# 9. TRAINER
# =========================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_dataset["train"],

    data_collator=data_collator
)

# =========================================================
# 10. ENTRENAMIENTO
# =========================================================

trainer.train()

# =========================================================
# 11. GUARDAR MODELO
# =========================================================

trainer.save_model("./qwen-clean")

tokenizer.save_pretrained("./qwen-clean")

print("Modelo limpio entrenado correctamente")