#pip uninstall -y unsloth unsloth_zoo
#pip install -q json-repair
#pip install --no-deps "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
#pip install --no-deps "unsloth_zoo @ git+https://github.com/unslothai/unsloth_zoo.git"
#pip install --no-deps xformers==0.0.28.post2 trl peft accelerate bitsandbytes tqdm
print("Unsloth installed")


import torch
from unsloth import FastLanguageModel
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import json
from json_repair import repair_json
import re
from collections import defaultdict
import random
from tqdm import tqdm
import time
from datetime import datetime
print("Libraries loaded")

print("Loading Llama-3.1-8B-Instruct in 4-bit...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",  # <- Модель изменена
    max_seq_length=8192,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
print("Applying torch.compile...")
model = torch.compile(model, mode="reduce-overhead")


# =========================
# 3.5. FIX PAD TOKEN
# =========================
tokenizer.padding_side = "left"
if tokenizer.pad_token_id is None or tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
print("pad_token set")
print("Llama-3.1-8B model ready")

# =========================
# 4. DATA + ASPECTS
# =========================
try:
    with open("dataset.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    print("dataset.json loaded (utf-8)")
except UnicodeDecodeError:
    try:
        with open("dataset.json", "r", encoding="cp1251") as f:
            data = json.load(f)
        print("dataset.json loaded (cp1251)")
    except:
        with open("dataset.json", "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        print("dataset.json loaded with errors=replace")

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

# =========================
# 5. PARSER AND PROMPT
# =========================
def improved_parse_json(text):
    if not isinstance(text, str):
        return {}
    text = text.strip()

    if "Ты — высококвалифицированный эксперт" in text or "ПРАВИЛА (обязательно соблюдать)" in text:
        json_pos = text.rfind("JSON:")
        if json_pos != -1:
            text = text[json_pos + 5:].strip()
        else:
            json_pos = text.rfind("{")
            if json_pos != -1:
                text = text[json_pos:]

    text = re.sub(r'```json\s*|\s*```', '', text)

    try:
        fixed = repair_json(text)
        parsed = json.loads(fixed)
        if isinstance(parsed, dict):
            return parsed
        elif isinstance(parsed, list) and parsed:
            return max((item for item in parsed if isinstance(item, dict)), key=lambda x: len(x), default={})
    except:
        pass

    candidates = re.findall(r'\{[\s\S]*?\}', text)
    if not candidates:
        candidates = re.findall(r'\{.*\}', text, re.DOTALL)

    best = {}
    max_keys = -1
    for cand in candidates[-6:]:
        try:
            fixed = repair_json(cand)
            p = json.loads(fixed)
            if isinstance(p, dict) and len(p) > max_keys:
                best = p
                max_keys = len(p)
        except:
            continue
    return best

def build_prompt(text, genre):
    genre_aspects = GENRE_ASPECTS.get(genre, [])
    all_aspects = BASE_ASPECTS + genre_aspects
    aspect_list = ", ".join(all_aspects)
    return f"""Ты — высококвалифицированный эксперт по анализу книжных отзывов.
Выполни точный многоаспектный анализ тональности.
Отзыв:
{text}
Жанр: {genre}
Разрешённые аспекты: {aspect_list}
ПРАВИЛА (обязательно соблюдать):
- Используй ТОЛЬКО аспекты из списка выше. НЕ ДОБАВЛЯЙ никакие другие.
- "mentioned": true — только если аспект явно или косвенно упомянут.
- "mentioned": false — если аспект не упомянут.
- "sentiment" указывай только если "mentioned": true.
- Допустимые значения sentiment: "positive", "negative", "neutral". Другие значения НЕ ИСПОЛЬЗУЙ.
- Ответ должен быть ИСКЛЮЧИТЕЛЬНО валидным JSON-объектом.
- Без объяснений, без ```json, без приветствий.
Пример формата:
{{"plot": {{"mentioned": true, "sentiment": "positive"}}, "characters": {{"mentioned": false}}, "recommendation": {{"mentioned": true, "sentiment": "positive"}}}}
JSON:"""

# =========================
# 6. VALIDATION
# =========================
def validate_prediction(pred, allowed_aspects):
    """Only format normalization, no error correction"""
    validated = {}
    valid_sentiments = ["positive", "negative", "neutral", "mixed"]

    for aspect in allowed_aspects:
        if aspect in pred and isinstance(pred[aspect], dict):
            val = pred[aspect]

            mentioned = False
            sentiment = None

            if "mentioned" in val:
                mentioned = bool(val["mentioned"])

            if "sentiment" in val:
                sentiment = val["sentiment"]

            if mentioned and sentiment not in valid_sentiments + [None]:
                print(f"WARNING: Aspect '{aspect}': invalid sentiment '{sentiment}'")
                sentiment = None

            validated[aspect] = {
                "mentioned": mentioned,
                "sentiment": sentiment if sentiment in valid_sentiments else None
            }
        else:
            validated[aspect] = {"mentioned": False, "sentiment": None}

    return validated

# =========================
# 7. ENCODING 
# =========================
def encode_sentiment(x):
    if not isinstance(x, dict) or not x.get("mentioned", False):
        return 0
    s = x.get("sentiment")
    if s == "positive": return 1
    if s == "negative": return 2
    if s == "neutral": return 3
    if s == "mixed": return 4
    return 0

def encode_detection(x):
    if not isinstance(x, dict):
        return 0
    return 1 if x.get("mentioned", False) else 0

# =========================
# 8. SAMPLING 
# =========================
random.seed(42)
genre_groups = defaultdict(list)
for sample in data:
    genre_groups[sample["genre"]].append(sample)

selected_samples = []
for genre, group in genre_groups.items():
    k = min(30, len(group))
    selected_samples.extend(random.sample(group, k))

random.shuffle(selected_samples)
selected_samples = selected_samples[:300]
print(f"\nSelected {len(selected_samples)} samples (stratified by genre)")

genre_counts = defaultdict(int)
for sample in selected_samples:
    genre_counts[sample["genre"]] += 1
print("\nGenre distribution:")
for genre, count in sorted(genre_counts.items()):
    print(f"  {genre}: {count} reviews")

# =========================
# 9. BATCH INFERENCE
# =========================
batch_size = 4
MAX_REVIEW_TOKENS = 2800
results = []
print(f"\nRunning batch inference (batch_size={batch_size})...")

def generate_batch(prompts):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3800).to("cuda")
    input_lengths = inputs.attention_mask.sum(dim=1).tolist()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            repetition_penalty=1.08,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return outputs, input_lengths

start_time = time.time()

for i in tqdm(range(0, len(selected_samples), batch_size), desc="Processing batches"):
    batch = selected_samples[i:i + batch_size]
    prompts = []
    for sample in batch:
        review_text = sample["review_text"]
        encoded = tokenizer.encode(review_text, add_special_tokens=False)
        if len(encoded) > MAX_REVIEW_TOKENS:
            encoded = encoded[:MAX_REVIEW_TOKENS]
            review_text = tokenizer.decode(encoded, skip_special_tokens=True) + "\n... [review truncated]"
        prompts.append(build_prompt(review_text, sample["genre"]))

    outputs, input_lengths = generate_batch(prompts)

    for j, sample in enumerate(batch):
        generated_tokens = outputs[j][input_lengths[j]:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        parsed = improved_parse_json(response)

        allowed_aspects = BASE_ASPECTS + GENRE_ASPECTS.get(sample["genre"], [])
        validated_pred = validate_prediction(parsed, allowed_aspects)

        results.append({
            "id": sample["id"],
            "genre": sample["genre"],
            "true": sample,
            "pred": validated_pred,
        })

inference_time = time.time() - start_time
print(f"\nProcessing completed. Processed {len(results)} reviews.")
print(f"Generation time: {inference_time:.2f} seconds ({inference_time/60:.2f} minutes)")

# =========================
# 10. METRICS
# =========================
y_true_sentiment, y_pred_sentiment = [], []
y_true_detection, y_pred_detection = [], []
aspect_scores_sentiment = defaultdict(lambda: {"t": [], "p": []})
aspect_scores_detection = defaultdict(lambda: {"t": [], "p": []})
exact_match = 0
total = len(results)

for r in results:
    true = r["true"]
    pred_raw = r.get("pred", {}) if isinstance(r.get("pred"), dict) else {}
    genre = r["genre"]

    allowed = set(BASE_ASPECTS + GENRE_ASPECTS.get(genre, []))

    gt = {}
    for k, v in true.get("base", {}).items():
        if k in allowed: gt[k] = v
    for k, v in true.get("genre_specific", {}).items():
        if k in allowed: gt[k] = v

    pred = {k: v for k, v in pred_raw.items() if k in allowed}

    all_aspects = set(gt.keys()) | set(pred.keys())
    full_match = True

    for a in all_aspects:
        t = gt.get(a, {"mentioned": False, "sentiment": None})
        p = pred.get(a, {"mentioned": False, "sentiment": None})

        y_true_sentiment.append(encode_sentiment(t))
        y_pred_sentiment.append(encode_sentiment(p))
        aspect_scores_sentiment[a]["t"].append(encode_sentiment(t))
        aspect_scores_sentiment[a]["p"].append(encode_sentiment(p))

        y_true_detection.append(encode_detection(t))
        y_pred_detection.append(encode_detection(p))
        aspect_scores_detection[a]["t"].append(encode_detection(t))
        aspect_scores_detection[a]["p"].append(encode_detection(p))

        if t != p:
            full_match = False

    if full_match and len(all_aspects) > 0:
        exact_match += 1

# Overall metrics
macro_f1_sentiment = f1_score(y_true_sentiment, y_pred_sentiment, average="macro", zero_division=0)
micro_f1_sentiment = f1_score(y_true_sentiment, y_pred_sentiment, average="micro", zero_division=0)
detection_f1 = f1_score(y_true_detection, y_pred_detection, zero_division=0)
detection_accuracy = accuracy_score(y_true_detection, y_pred_detection)
hamming_loss = sum(1 for a, b in zip(y_true_sentiment, y_pred_sentiment) if a != b) / len(y_true_sentiment)

print("\n" + "="*80)
print("ZERO-SHOT RESULTS — LLAMA-3.1-8B")
print("="*80)
print(f"Macro F1 (sentiment):      {macro_f1_sentiment:.4f}")
print(f"Micro F1 (sentiment):      {micro_f1_sentiment:.4f}")
print(f"Detection F1:              {detection_f1:.4f}")
print(f"Detection Accuracy:        {detection_accuracy:.4f}")
print(f"Exact Match:               {exact_match}/{total} ({exact_match/total:.4f})")
print(f"Hamming Loss:              {hamming_loss:.4f}")
print(f"Sentiment-Detection Gap:   {detection_f1 - macro_f1_sentiment:.4f}")

print("\n" + "="*80)
print("PER-ASPECT SENTIMENT METRICS (mention + sentiment)")
print("="*80)
print(f"{'Aspect':<20} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<8}")
print("-"*80)

for a in sorted(aspect_scores_sentiment.keys()):
    scores = aspect_scores_sentiment[a]
    if len(scores["t"]) == 0:
        continue
    p = precision_score(scores["t"], scores["p"], average="macro", zero_division=0)
    r = recall_score(scores["t"], scores["p"], average="macro", zero_division=0)
    f = f1_score(scores["t"], scores["p"], average="macro", zero_division=0)
    support = len(scores["t"])
    print(f"{a:<20} {p:<10.3f} {r:<10.3f} {f:<10.3f} {support:<8}")

print("\n" + "="*80)
print("PER-ASPECT DETECTION METRICS (only mention)")
print("="*80)
print(f"{'Aspect':<20} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<8}")
print("-"*80)

for a in sorted(aspect_scores_detection.keys()):
    scores = aspect_scores_detection[a]
    if len(scores["t"]) == 0:
        continue
    p = precision_score(scores["t"], scores["p"], zero_division=0)
    r = recall_score(scores["t"], scores["p"], zero_division=0)
    f = f1_score(scores["t"], scores["p"], zero_division=0)
    support = len(scores["t"])
    print(f"{a:<20} {p:<10.3f} {r:<10.3f} {f:<10.3f} {support:<8}")

print("\n" + "="*80)
print("GAP ANALYSIS (Detection F1 - Sentiment F1)")
print("="*80)
print(f"{'Aspect':<20} {'Detect F1':<12} {'Sent F1':<12} {'Gap':<10} {'Interpretation':<30}")
print("-"*80)

for a in sorted(aspect_scores_detection.keys()):
    if a not in aspect_scores_sentiment:
        continue

    det_scores = aspect_scores_detection[a]
    sent_scores = aspect_scores_sentiment[a]

    if len(det_scores["t"]) == 0:
        continue

    det_f1 = f1_score(det_scores["t"], det_scores["p"], zero_division=0)
    sent_f1 = f1_score(sent_scores["t"], sent_scores["p"], average="macro", zero_division=0)
    gap = det_f1 - sent_f1

    if gap > 0.3:
        interp = "FINDS BUT SENTIMENT WRONG"
    elif gap > 0.1:
        interp = "FINDS, often wrong sentiment"
    elif gap > 0:
        interp = "FINDS, good sentiment"
    else:
        interp = "PROBLEMS with detection"

    print(f"{a:<20} {det_f1:<12.3f} {sent_f1:<12.3f} {gap:<10.3f} {interp:<30}")

# =========================
# 11. DIAGNOSTICS
# =========================
print("\n" + "="*80)
print("DIAGNOSTICS")
print("="*80)

avg_pred_aspects = sum(len([a for a in r["pred"] if r["pred"][a]["mentioned"]]) for r in results) / len(results)

gt_aspects_count = []
for r in results:
    true = r["true"]
    count = 0
    for v in true.get("base", {}).values():
        if v.get("mentioned", False):
            count += 1
    for v in true.get("genre_specific", {}).values():
        if v.get("mentioned", False):
            count += 1
    gt_aspects_count.append(count)
avg_true_aspects = sum(gt_aspects_count) / len(results)

print(f"Average mentioned aspects:")
print(f"   Ground Truth: {avg_true_aspects:.1f}")
print(f"   Predictions: {avg_pred_aspects:.1f}")
print(f"   Difference: {avg_pred_aspects - avg_true_aspects:.1f}")

valid_responses = sum(1 for r in results if len(r["pred"]) > 0)
print(f"\nJSON parsing quality: {valid_responses}/{total} ({valid_responses/total:.1%})")

total_predictions = len(y_true_detection)
correct_detections = sum(1 for t, p in zip(y_true_detection, y_pred_detection) if t == 1 and p == 1)
false_positives = sum(1 for t, p in zip(y_true_detection, y_pred_detection) if t == 0 and p == 1)
false_negatives = sum(1 for t, p in zip(y_true_detection, y_pred_detection) if t == 1 and p == 0)

print(f"\nDetection statistics (over all aspects):")
print(f"   Total predictions: {total_predictions}")
print(f"   Correct detections: {correct_detections} ({correct_detections/total_predictions*100:.1f}%)")
print(f"   False positives: {false_positives} ({false_positives/total_predictions*100:.1f}%)")
print(f"   False negatives: {false_negatives} ({false_negatives/total_predictions*100:.1f}%)")

# =========================
# 12. SAVE RESULTS
# =========================
output_file = f"zero_shot_llama3_1_8b_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
final_data = {
    "metadata": {
        "model": "Llama-3.1-8B-Instruct 4-bit",
        "samples": len(results),
        "batch_size": batch_size,
        "max_seq_length": 8192,
        "max_new_tokens": 400,
        "max_review_tokens": MAX_REVIEW_TOKENS,
        "inference_time_seconds": round(inference_time, 2),
        "inference_time_minutes": round(inference_time / 60, 2),
        "generation_config": {
            "temperature": 0.0,
            "top_p": 1.0,
            "do_sample": False,
            "repetition_penalty": 1.08
        }
    },
    "metrics": {
        "macro_f1_sentiment": macro_f1_sentiment,
        "micro_f1_sentiment": micro_f1_sentiment,
        "detection_f1": detection_f1,
        "detection_accuracy": detection_accuracy,
        "exact_match_rate": exact_match/total,
        "hamming_loss": hamming_loss,
        "sentiment_detection_gap": detection_f1 - macro_f1_sentiment
    },
    "diagnostics": {
        "avg_true_aspects": avg_true_aspects,
        "avg_pred_aspects": avg_pred_aspects,
        "json_parse_rate": valid_responses/total,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    },
    "results": results
}

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(final_data, f, ensure_ascii=False, indent=2)

print(f"\nResults saved to: {output_file}")
print("\nExperiment completed.")