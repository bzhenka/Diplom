#!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"


import os
import json
import re
import torch
import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
from unsloth import FastLanguageModel
from transformers import AutoTokenizer
from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import Optional, Literal, Dict, Any
from peft import PeftModel
import gc
import warnings
warnings.filterwarnings("ignore")


DATASET_PATH = "/kaggle/input/datasets/bzhenka/datasetlast/deepseek_aspects_reviews.json"
MODEL_PATH = "/kaggle/input/datasets/bzhenka/gemma-model/gemma_lora_adapter_best" 
base_model_name = "unsloth/gemma-2-9b-it-bnb-4bit"  

MAX_SEQ_LENGTH = 4096
MAX_REVIEW_TOKENS = 3500
USE_SUBSET = False           
TEST_SUBSET_SIZE = 300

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

Верни ТОЛЬКО JSON (без пояснений, без ```json). Для каждого аспекта укажи "mentioned" (bool), если mentioned=true, то "sentiment" (positive/negative/neutral/mixed), "score" (-1/0/1), "confidence" (0-1).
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

# ===============================
# 4. PYDANTIC МОДЕЛЬ ДЛЯ ВАЛИДАЦИИ СХЕМЫ
# ===============================
class AspectMetadata(BaseModel):
    mentioned: bool
    sentiment: Optional[Literal["positive", "negative", "neutral", "mixed"]] = None
    score: Optional[Literal[-1, 0, 1]] = None
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator('sentiment', 'score', mode='after')
    def check_mentioned_consistency(cls, v, info):
        if info.data.get('mentioned') is False and v is not None:
            raise ValueError(f'When mentioned=False, {info.field_name} must be None')
        return v

def validate_full_response(pred: Dict[str, Any], genre: str) -> tuple[bool, list]:
    all_aspects = BASE_ASPECTS + GENRE_ASPECTS.get(genre, [])
    errors = []
    for asp in all_aspects:
        if asp not in pred:
            errors.append(f"Missing aspect: '{asp}'")
            continue
        try:
            AspectMetadata(**pred[asp])
        except ValidationError as e:
            errors.append(f"Aspect '{asp}': {e.errors()}")
    extra = set(pred.keys()) - set(all_aspects)
    if extra:
        errors.append(f"Extra aspects: {extra}")
    return len(errors) == 0, errors

# ===============================
# 5. ЗАГРУЗКА ДАННЫХ И ФОРМИРОВАНИЕ ТЕСТОВОЙ ВЫБОРКИ
# ===============================
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    raw_data = json.load(f)
print(f"Загружено {len(raw_data)} отзывов")

_, val_test = train_test_split(raw_data, test_size=0.20, random_state=42,
                               stratify=[s.get("genre", "unknown") for s in raw_data])
_, test_data = train_test_split(val_test, test_size=0.50, random_state=42,
                                stratify=[s.get("genre", "unknown") for s in val_test])

if USE_SUBSET and len(test_data) > TEST_SUBSET_SIZE:
    import random
    random.seed(42)
    test_data = random.sample(test_data, TEST_SUBSET_SIZE)
print(f"Тестовая выборка: {len(test_data)} примеров")

# ===============================
# 6. ЗАГРУЗКА МОДЕЛИ И АДАПТЕРА
# ===============================
print("Загрузка базовой модели и адаптера...")
base_model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=base_model_name,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    device_map={"": 0},   # загрузить всё на GPU 0
)
model = PeftModel.from_pretrained(base_model, MODEL_PATH)
# Явно перемещаем модель на ту же GPU (хотя она уже там)
model = model.to("cuda:0")
FastLanguageModel.for_inference(model)
model.eval()

# ===============================
# 7. ИНФЕРЕНС И СБОР МЕТРИК (с обрезкой отзывов)
# ===============================
all_possible_aspects = set(BASE_ASPECTS)
for lst in GENRE_ASPECTS.values():
    all_possible_aspects.update(lst)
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
structural_errors = 0

print("Начинаем инференс...")
for idx, sample in enumerate(test_data):
    if idx % 50 == 0:
        print(f"  Обработано {idx+1}/{len(test_data)}")
        torch.cuda.empty_cache()
        gc.collect()

    genre = sample["genre"]
    # Обрезаем отзыв до MAX_REVIEW_TOKENS
    review_text = sample["review_text"]
    tokens = tokenizer.encode(review_text, add_special_tokens=False)
    if len(tokens) > MAX_REVIEW_TOKENS:
        tokens = tokens[:MAX_REVIEW_TOKENS]
        review_text = tokenizer.decode(tokens, skip_special_tokens=True)

    gt = build_full_ground_truth(sample)
    prompt = build_prompt(review_text, genre)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.0, do_sample=False)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    pred = extract_json(generated)

    # Валидация Pydantic
    is_valid, _ = validate_full_response(pred, genre)
    if not is_valid:
        structural_errors += 1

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

# ===============================
# 8. РАСЧЁТ ИТОГОВЫХ МЕТРИК
# ===============================
exact_match = exact_match_count / len(test_data) * 100
hamming_loss = total_hamming_errors / total_aspects_evaluated if total_aspects_evaluated else 0.0

# Sentiment macro/micro F1
sent_f1_scores = []
for asp in all_aspects:
    if asp in aspect_true_sent and len(aspect_true_sent[asp]) > 0:
        _, _, f, _ = precision_recall_fscore_support(
            aspect_true_sent[asp], aspect_pred_sent[asp],
            average='macro', zero_division=0
        )
        sent_f1_scores.append(f)
macro_sent_f1 = np.mean(sent_f1_scores) if sent_f1_scores else 0.0

all_true_sent = [v for lst in aspect_true_sent.values() for v in lst]
all_pred_sent = [v for lst in aspect_pred_sent.values() for v in lst]
micro_sent_f1 = f1_score(all_true_sent, all_pred_sent, average='micro', zero_division=0)

# Detection F1
det_f1_scores = []
for asp in all_aspects:
    if asp in aspect_true_det and len(aspect_true_det[asp]) > 0:
        _, _, f, _ = precision_recall_fscore_support(
            aspect_true_det[asp], aspect_pred_det[asp],
            average='binary', zero_division=0
        )
        det_f1_scores.append(f)
macro_det_f1 = np.mean(det_f1_scores) if det_f1_scores else 0.0
all_true_det = [v for lst in aspect_true_det.values() for v in lst]
all_pred_det = [v for lst in aspect_pred_det.values() for v in lst]
micro_det_f1 = f1_score(all_true_det, all_pred_det, average='binary', zero_division=0)
det_accuracy = accuracy_score(all_true_det, all_pred_det)

# ===============================
# 9. ВЫВОД И СОХРАНЕНИЕ ОТЧЁТА
# ===============================
print("\n" + "="*80)
print(f"ОЦЕНКА МОДЕЛИ (Llama-3.1-8B) на {len(test_data)} примерах")
print("="*80)
print(f"Macro F1 (sentiment):      {macro_sent_f1:.4f}")
print(f"Micro F1 (sentiment):      {micro_sent_f1:.4f}")
print(f"Detection Macro F1:        {macro_det_f1:.4f}")
print(f"Detection Micro F1:        {micro_det_f1:.4f}")
print(f"Detection Accuracy:        {det_accuracy:.4f}")
print(f"Exact Match:               {exact_match_count}/{len(test_data)} ({exact_match:.2f}%)")
print(f"Hamming Loss:              {hamming_loss:.4f}")
print(f"Sentiment-Detection Gap:   {macro_det_f1 - macro_sent_f1:.4f}")
print(f"Structural Error Rate (invalid JSON schema): {structural_errors}/{len(test_data)} ({structural_errors/len(test_data)*100:.2f}%)")
print("")

# Сохраняем отчёт
report = {
    "model": "Llama-3.1-8B",
    "max_seq_length": MAX_SEQ_LENGTH,
    "max_review_tokens": MAX_REVIEW_TOKENS,
    "num_test_samples": len(test_data),
    "macro_sentiment_f1": macro_sent_f1,
    "micro_sentiment_f1": micro_sent_f1,
    "detection_macro_f1": macro_det_f1,
    "detection_micro_f1": micro_det_f1,
    "detection_accuracy": det_accuracy,
    "exact_match_percent": exact_match,
    "hamming_loss": hamming_loss,
    "sentiment_detection_gap": macro_det_f1 - macro_sent_f1,
    "structural_error_rate": structural_errors / len(test_data) * 100
}
with open("/kaggle/working/evaluation_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print("Отчёт сохранён в /kaggle/working/evaluation_report.json")

# Очистка
del model, base_model
torch.cuda.empty_cache()
gc.collect()
print("\nОценка завершена.")