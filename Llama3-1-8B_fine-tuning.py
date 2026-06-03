#!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import re
import gc
import torch
import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from transformers import AutoTokenizer
from datetime import datetime
import zipfile
import shutil
import warnings
warnings.filterwarnings("ignore")


DATASET_PATH = "/kaggle/input/datasets/whatever125/datasetnew/deepseek_aspects_reviews.json"  
OUTPUT_DIR = "/kaggle/working/llama_lora_adapter"
BEST_MODEL_DIR = "/kaggle/working/llama_lora_adapter_best"

MODEL_NAME = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 4096
MAX_REVIEW_TOKENS = 3500
NUM_EPOCHS = 2
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 32
LEARNING_RATE = 1e-4

BASE_ASPECTS = ["plot", "characters", "writing_style", "emotion", "overall_impression", "recommendation"]
GENRE_ASPECTS = {
    "Young Adult": ["pacing", "relatability"],
    "Фэнтези": ["worldbuilding", "magic_system"],
    "Детектив / Триллер": ["investigation", "tension"],
    "Романтика": ["love_story", "chemistry"],
    "Научная фантастика": ["ideas", "plausibility"],
    "Классика": ["depth", "philosophy"],
    "Нон-фикшн": ["usefulness", "insights"],
    "Ужасы / Мистика": ["atmosphere", "scare_factor"],
    "Детская литература": ["fun", "educational", "illustrations"],
    "Трагедия": ["depth", "philosophy"]
}

def build_prompt(review_text, genre):
    genre_aspects = GENRE_ASPECTS.get(genre, [])
    all_aspects = BASE_ASPECTS + genre_aspects
    aspect_list = ", ".join(all_aspects)
    return f"""Ты — эксперт по анализу отзывов о книгах. Выполни многоаспектный анализ тональности.

Отзыв:
{review_text}

Жанр: {genre}
Разрешённые аспекты: {aspect_list}

Верни ТОЛЬКО JSON (без пояснений, без ```json). Для каждого аспекта укажи "mentioned" (bool), если mentioned=true, то "sentiment" (positive/negative/neutral), "score" (-1/0/1), "confidence" (0-1).
JSON:"""

def build_full_ground_truth(sample):
    genre = sample["genre"]
    genre_aspects = GENRE_ASPECTS.get(genre, [])
    all_aspects = BASE_ASPECTS + genre_aspects
    gt = {}
    for asp in BASE_ASPECTS:
        if asp in sample.get("base", {}):
            gt[asp] = sample["base"][asp]
        else:
            gt[asp] = {"mentioned": False}
    for asp in genre_aspects:
        if asp in sample.get("genre_specific", {}):
            gt[asp] = sample["genre_specific"][asp]
        else:
            gt[asp] = {"mentioned": False}
    return gt

def create_example(sample, tokenizer):
    review_text = sample["review_text"]
    tokens = tokenizer.encode(review_text, add_special_tokens=False)
    if len(tokens) > MAX_REVIEW_TOKENS:
        tokens = tokens[:MAX_REVIEW_TOKENS]
        review_text = tokenizer.decode(tokens, skip_special_tokens=True)
    genre = sample["genre"]
    gt = build_full_ground_truth(sample)
    prompt = build_prompt(review_text, genre)
    response = json.dumps(gt, ensure_ascii=False, indent=None)
    return {"text": prompt + "\n" + response}

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    raw_data = json.load(f)
print(f"Загружено {len(raw_data)} отзывов")

tokenizer_for_preproc = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer_for_preproc.pad_token is None:
    tokenizer_for_preproc.pad_token = tokenizer_for_preproc.eos_token

train_data, val_test = train_test_split(raw_data, test_size=0.20, random_state=42,
                                        stratify=[s.get("genre", "unknown") for s in raw_data])
val_data, test_data = train_test_split(val_test, test_size=0.50, random_state=42,
                                       stratify=[s.get("genre", "unknown") for s in val_test])
print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

train_examples = [create_example(s, tokenizer_for_preproc) for s in train_data]
val_examples   = [create_example(s, tokenizer_for_preproc) for s in val_data]

train_dataset = Dataset.from_list(train_examples)
val_dataset   = Dataset.from_list(val_examples)

del tokenizer_for_preproc
gc.collect()
torch.cuda.empty_cache()

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    device_map="auto",
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head", "embed_tokens"],
    use_rslora=True,
)

sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=10,
    eval_strategy="epoch",   
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
    optim="adamw_8bit",
    lr_scheduler_type="cosine",
    packing=False,
    dataset_text_field="text",
    dataloader_num_workers=2,
    gradient_checkpointing=True,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=sft_config,
    max_seq_length=MAX_SEQ_LENGTH,
)

print("Начинаем обучение Llama-3.1-8B...")
trainer.train()

model.save_pretrained(BEST_MODEL_DIR)
tokenizer.save_pretrained(BEST_MODEL_DIR)
print(f"Лучшая модель сохранена в {BEST_MODEL_DIR}")


if os.path.exists(OUTPUT_DIR):
    for item in os.listdir(OUTPUT_DIR):
        if item.startswith("checkpoint-"):
            chk_path = os.path.join(OUTPUT_DIR, item)
            if os.path.isdir(chk_path):
                shutil.rmtree(chk_path)
                print(f"Удалён чекпоинт {chk_path}")

shutil.rmtree("/root/.cache/huggingface", ignore_errors=True)
shutil.rmtree("/root/.cache/pip", ignore_errors=True)

for f in os.listdir("/kaggle/working"):
    if f.endswith(".zip"):
        os.remove(os.path.join("/kaggle/working", f))

gc.collect()
torch.cuda.empty_cache()

zip_path = f"/kaggle/working/llama_lora_adapter_best.zip"
print("Создание ZIP архива...")
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, _, files in os.walk(BEST_MODEL_DIR)
        for file in files:
            full = os.path.join(root, file)
            arc = os.path.relpath(full, start=os.path.dirname(BEST_MODEL_DIR))
            zipf.write(full, arc)

size_mb = os.path.getsize(zip_path) / (1024*1024)
print(f"Архив создан: {zip_path} (размер: {size_mb:.1f} MB)")

from IPython.display import FileLink, display
display(FileLink(zip_path))

print("Обучение Llama-3.1-8B завершено.")
