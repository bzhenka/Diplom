#!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
#!pip install ifeval
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import re
import gc
import torch
import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from transformers import AutoTokenizer
from datetime import datetime
import zipfile
import warnings
warnings.filterwarnings("ignore")

DATASET_PATH = "/kaggle/input/datasets/whatever125/datasetnew/deepseek_aspects_reviews.json"
OUTPUT_DIR = "/kaggle/working/qwen_lora_adapter"
BEST_MODEL_DIR = "/kaggle/working/qwen_lora_adapter_best"
LOG_DIR = "/kaggle/working/logs"
os.makedirs(LOG_DIR, exist_ok=True)

MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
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
print(f"📊 Загружено {len(raw_data)} отзывов")

tokenizer_for_preproc = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer_for_preproc.pad_token is None:
    tokenizer_for_preproc.pad_token = tokenizer_for_preproc.eos_token

train_data, val_test = train_test_split(raw_data, test_size=0.20, random_state=42,
                                        stratify=[s.get("genre", "unknown") for s in raw_data])
val_data, test_data = train_test_split(val_test, test_size=0.50, random_state=42,
                                       stratify=[s.get("genre", "unknown") for s in val_test])
print(f"📦 Разбиение: Train {len(train_data)} | Val {len(val_data)} | Test {len(test_data)}")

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

print("🚀 Запуск обучения с gradient_checkpointing...")
trainer.train()

model.save_pretrained(BEST_MODEL_DIR)
tokenizer.save_pretrained(BEST_MODEL_DIR)
print(f"Модель сохранена в {BEST_MODEL_DIR}")


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
zip_path = f"/kaggle/working/qwen_lora_adapter_{timestamp}.zip"
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, _, files in os.walk(BEST_MODEL_DIR):
        for file in files:
            full = os.path.join(root, file)
            arc = os.path.relpath(full, start=os.path.dirname(BEST_MODEL_DIR))
            zipf.write(full, arc)
print(f"Архив создан: {zip_path}")

print("\nОбучение завершено успешно!")

# ===============================
# 7. РАСШИРЕННАЯ ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ
# ===============================
print("\n" + "="*80)
print("РАСШИРЕННАЯ ОЦЕНКА НА TEST SET")
print("="*80)

FastLanguageModel.for_inference(model)
model.eval()

def extract_json(text):
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            return {}
    return {}

def get_sentiment_status(info):
    if not info.get("mentioned", False):
        return "not_mentioned"
    return info.get("sentiment", "not_mentioned")

def get_detection_binary(info):
    return 1 if info.get("mentioned", False) else 0

all_possible_aspects = set(BASE_ASPECTS)
for asp_list in GENRE_ASPECTS.values():
    all_possible_aspects.update(asp_list)
all_aspects = sorted(all_possible_aspects)

aspect_true_sent = defaultdict(list)
aspect_pred_sent = defaultdict(list)
aspect_true_det = defaultdict(list)
aspect_pred_det = defaultdict(list)

exact_match_count = 0
total_hamming_errors = 0
total_aspects_evaluated = 0
parse_failures = 0

gt_mentions = 0
pred_mentions = 0
tp = fp = fn = 0

for sample in test_data:
    genre = sample["genre"]
    gt = build_full_ground_truth(sample)
    prompt = build_prompt(sample["review_text"], genre)
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.0, do_sample=False)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    pred = extract_json(generated)
    
    if not pred:
        parse_failures += 1
    
    if pred == gt:
        exact_match_count += 1
    
    relevant_aspects = BASE_ASPECTS + GENRE_ASPECTS.get(genre, [])
    for asp in relevant_aspects:
        total_aspects_evaluated += 1
        
        gt_info = gt.get(asp, {"mentioned": False})
        pred_info = pred.get(asp, {"mentioned": False})
        
        true_sent = get_sentiment_status(gt_info)
        pred_sent = get_sentiment_status(pred_info)
        aspect_true_sent[asp].append(true_sent)
        aspect_pred_sent[asp].append(pred_sent)
        
        true_det = get_detection_binary(gt_info)
        pred_det = get_detection_binary(pred_info)
        aspect_true_det[asp].append(true_det)
        aspect_pred_det[asp].append(pred_det)
        
        if true_det == 1:
            gt_mentions += 1
            if pred_det == 1:
                tp += 1
            else:
                fn += 1
        else:
            if pred_det == 1:
                fp += 1
        
        if true_sent != pred_sent:
            total_hamming_errors += 1

exact_match = exact_match_count / len(test_data) * 100
hamming_loss = total_hamming_errors / total_aspects_evaluated if total_aspects_evaluated else 0.0
print(f"Exact Match:          {exact_match:.2f}%")
print(f"Hamming Loss:         {hamming_loss:.4f}")
print(f"JSON Parse Failures:  {parse_failures}/{len(test_data)} ({parse_failures/len(test_data)*100:.1f}%)")
print("-"*80)

sent_f1_scores = []
for asp in all_aspects:
    if asp in aspect_true_sent and len(aspect_true_sent[asp]) > 0:
        _, _, f, _ = precision_recall_fscore_support(
            aspect_true_sent[asp], aspect_pred_sent[asp],
            average='macro', zero_division=0
        )
        sent_f1_scores.append(f)
macro_sent_f1 = np.mean(sent_f1_scores) if sent_f1_scores else 0.0
print(f"Macro F1 (sentiment): {macro_sent_f1:.4f}")

all_true_sent = [item for lst in aspect_true_sent.values() for item in lst]
all_pred_sent = [item for lst in aspect_pred_sent.values() for item in lst]
micro_sent_f1 = f1_score(all_true_sent, all_pred_sent, average='micro', zero_division=0)
print(f"Micro F1 (sentiment): {micro_sent_f1:.4f}")
print("-"*80)

det_f1_scores = []
for asp in all_aspects:
    if asp in aspect_true_det and len(aspect_true_det[asp]) > 0:
        _, _, f, _ = precision_recall_fscore_support(
            aspect_true_det[asp], aspect_pred_det[asp],
            average='binary', zero_division=0
        )
        det_f1_scores.append(f)
macro_det_f1 = np.mean(det_f1_scores) if det_f1_scores else 0.0
all_true_det = [item for lst in aspect_true_det.values() for item in lst]
all_pred_det = [item for lst in aspect_pred_det.values() for item in lst]
print(f"Detection Macro F1:   {macro_det_f1:.4f}")
print(f"Detection Micro F1:   {f1_score(all_true_det, all_pred_det, average='binary', zero_division=0):.4f}")
print(f"Detection Accuracy:   {accuracy_score(all_true_det, all_pred_det):.4f}")
print("-"*80)

print(f"Среднее упоминаний GT:  {gt_mentions / len(test_data):.2f}")
print(f"Среднее упоминаний Pred: {pred_mentions / len(test_data):.2f}")
print(f"Разница (Pred-GT):       {(pred_mentions - gt_mentions) / len(test_data):+.2f}")
print(f"TP: {tp}, FP: {fp}, FN: {fn}")
sent_det_gap = macro_det_f1 - macro_sent_f1
print(f"Sentiment-Detection Gap: {sent_det_gap:.4f}")

f1_per_aspect = {}
for asp in all_aspects:
    if asp in aspect_true_sent and len(aspect_true_sent[asp]) > 10:
        _, _, f, _ = precision_recall_fscore_support(
            aspect_true_sent[asp], aspect_pred_sent[asp],
            average='macro', zero_division=0
        )
        f1_per_aspect[asp] = f
if f1_per_aspect:
    best = max(f1_per_aspect.items(), key=lambda x: x[1])
    worst = min(f1_per_aspect.items(), key=lambda x: x[1])
    print(f"\nЛучший аспект по F1: {best[0]} ({best[1]:.4f})")
    print(f"Худший аспект по F1: {worst[0]} ({worst[1]:.4f})")

print("\n" + "="*80)
print("ЗАПУСК БЕНЧМАРКА IFEval")
print("="*80)

try:
    from ifeval import IFEval
    from datasets import load_dataset
    print("Загрузка датасета IFEval...")
    ifeval_dataset = load_dataset("google/IFEval", split="train")
    print(f"Загружено {len(ifeval_dataset)} промптов")
    
    def generate_response(prompt):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LENGTH).to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.0,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if generated.startswith(prompt):
            generated = generated[len(prompt):].strip()
        return generated

    responses = []
    for i, example in enumerate(ifeval_dataset):
        prompt = example["prompt"]
        resp = generate_response(prompt)
        responses.append(resp)
        if (i+1) % 50 == 0:
            print(f"  Обработано {i+1}/{len(ifeval_dataset)}")

    evaluator = IFEval()
    results = evaluator.evaluate(ifeval_dataset, responses)

    print("\n" + "="*80)
    print("РЕЗУЛЬТАТЫ IFEval")
    print("="*80)
    print(f"Prompt-level Strict Accuracy:  {results.get('prompt_level_strict_accuracy', 0):.2%}")
    print(f"Instruction-level Strict Acc:  {results.get('inst_level_strict_accuracy', 0):.2%}")
    print(f"Prompt-level Loose Accuracy:   {results.get('prompt_level_loose_accuracy', 0):.2%}")
    print(f"Instruction-level Loose Acc:   {results.get('inst_level_loose_accuracy', 0):.2%}")
    
    ifeval_path = os.path.join(LOG_DIR, "ifeval_results.json")
    with open(ifeval_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Отчёт IFEval сохранён в {ifeval_path}")
except Exception as e:
    print(f"IFEval не выполнен: {e}")

def predict_review(review_text, genre):
    prompt = build_prompt(review_text, genre)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.0, do_sample=False)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return extract_json(generated)

if len(test_data) > 0:
    sample = test_data[0]
    pred = predict_review(sample["review_text"][:1000], sample["genre"])
    print("\nПример инференса:")
    print(f"Жанр: {sample['genre']}")
    print(f"Предсказание: {json.dumps(pred, ensure_ascii=False, indent=2)[:500]}...")
