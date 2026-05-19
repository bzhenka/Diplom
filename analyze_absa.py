#!pip install --upgrade unsloth unsloth_zoo
#!pip install torch transformers peft accelerate bitsandbytes gradio

import torch
import gradio as gr
import json
import re
from unsloth import FastLanguageModel
from peft import PeftModel

REPO_ID = "Bzhenka/my-lora-adapter"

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

MAX_REVIEW_TOKENS = 2500
MAX_NEW_TOKENS = 500
TEMPERATURE = 0.0
REPETITION_PENALTY = 1.0

base_model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    max_seq_length=4096,
    load_in_4bit=True,
    device_map="auto",
)

print(f"Загрузка адаптера из {REPO_ID}...")
model = PeftModel.from_pretrained(base_model, REPO_ID)

FastLanguageModel.for_inference(model)
model.eval()


def build_chat_prompt(review_text, genre):
    genre_aspects = GENRE_ASPECTS.get(genre, [])
    all_aspects = BASE_ASPECTS + genre_aspects
    aspect_list = ", ".join(all_aspects)
    messages = [
        {"role": "system", "content": "Ты — эксперт по анализу отзывов о книгах. Выполняй многоаспектный анализ тональности. Возвращай только JSON без пояснений."},
        {"role": "user", "content": f"""Отзыв:\n{review_text}\n\nЖанр: {genre}\nРазрешённые аспекты: {aspect_list}\n\nВерни ТОЛЬКО JSON (без ```json). Для каждого аспекта укажи "mentioned" (bool), если mentioned=true, то "sentiment" (positive/negative/neutral), "score" (-1/0/1), "confidence" (0-1)."""}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def analyze_review(review_text, genre):
    if not review_text or not review_text.strip():
        return {"error": "Пустой отзыв"}
    cleaned = review_text.strip()
    if len(cleaned) < 20:
        return {"error": f"Слишком коротко ({len(cleaned)} символов)"}
    cyrillic = sum(1 for ch in cleaned if 'а' <= ch.lower() <= 'я')
    total_alpha = sum(1 for ch in cleaned if ch.isalpha())
    if total_alpha > 0 and (cyrillic / total_alpha) < 0.3:
        return {"error": "Отзыв должен быть на русском"}

    tokens = tokenizer.encode(cleaned, add_special_tokens=False)
    if len(tokens) > MAX_REVIEW_TOKENS:
        tokens = tokens[:MAX_REVIEW_TOKENS]
        cleaned = tokenizer.decode(tokens, skip_special_tokens=True)

    prompt = build_chat_prompt(cleaned, genre)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=False,
            repetition_penalty=REPETITION_PENALTY,
            num_beams=1,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            stop_strings=["<|eot_id|>"],
            tokenizer=tokenizer
        )

    full_response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    assistant_marker = "<|start_header_id|>assistant<|end_header_id|>"
    if assistant_marker in full_response:
        assistant_part = full_response.split(assistant_marker)[-1]
    else:
        assistant_part = full_response
    if "<|eot_id|>" in assistant_part:
        assistant_part = assistant_part.split("<|eot_id|>")[0]

    match = re.search(r'\{.*\}', assistant_part, re.DOTALL)
    if match:
        json_str = match.group(0)
        try:
            result = json.loads(json_str)
            if isinstance(result, dict):
                return result
            else:
                return {"error": "Ответ не является словарём", "raw": json_str[:200]}
        except json.JSONDecodeError as e:
            return {"error": f"Ошибка парсинга JSON: {str(e)}", "raw": json_str[:200]}
    else:
        return {"error": "JSON не найден в ответе модели", "raw": assistant_part[:200]}

gr.Interface(
    fn=analyze_review,
    inputs=[
        gr.Textbox(label="Текст отзыва", lines=10, placeholder="Введите отзыв на русском..."),
        gr.Dropdown(choices=list(GENRE_ASPECTS.keys()), label="Жанр")
    ],
    outputs=gr.JSON(label="Результат анализа"),
    title="Многоаспектный анализ тональности отзывов о книгах",
    allow_flagging="never"
).launch(share=True)