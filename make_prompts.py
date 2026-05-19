import json
import os
import re


BATCH_DIR = "batches"
PROMPT_DIR = "prompts"

GENRE_MAP = {
    "Young Adult": "pacing, relatability",
    "Классика": "depth, philosophy",
    "Научная фантастика": "ideas, plausibility",
    "Нон-фикшн": "usefulness, insights",
    "Фэнтези": "worldbuilding, magic_system",
    "Детектив / Триллер": "investigation, tension",
    "Романтика": "love_story, chemistry",
    "Ужасы / Мистика": "atmosphere, scare_factor",
    "Детская": "fun, educational, illustrations"
}


GENRE_DEFINITIONS_MAP = {
    "Детектив /Триллер": """
- investigation — расследование, поиск улик, логическая цепочка, ход мыслей детектива, раскрытие дела
- tension — напряжение, suspense, страх, тревога, неожиданные повороты, "не оторваться"
""",
    "Young Adult": """
- pacing — динамика сюжета, "не оторваться", быстро читается, затягивает
- relatability — сопереживание персонажам, эмоциональная вовлечённость, ассоциация себя с героями
""",
    "Фэнтези": """
- worldbuilding — устройство мира, лор, структура мира
- magic_system — система магии, её правила и логика
""",
    "Классика": """
- depth — глубина тем, философские идеи
- philosophy — философские размышления, смысловые уровни текста
""",
    "Научная фантастика": """
- ideas — научные и концептуальные идеи
- plausibility — правдоподобие научных элементов
""",
    "Нон-фикшн": """
- usefulness — практическая польза
- insights — инсайты, новые знания
""",
    "Романтика": """
- love_story — развитие любовной линии
- chemistry — химия между персонажами
""",
    "Ужасы / Мистика": """
- atmosphere — атмосфера страха и напряжения
- scare_factor — пугающие элементы, хоррор-эффект
""",
    "Детская литература": """
- fun — развлекательность
- educational — обучающий элемент
- illustrations — визуальная составляющая (если есть)
"""
}


def normalize_genre(genre: str) -> str:
    genre = genre.strip()

    mapping = {
        "Детектив / Триллер": "Детектив/Триллер",
        "Детектив___Триллер": "Детектив/Триллер",

        "Ужасы / Мистика": "Ужасы/Мистика",
        "Ужасы___Мистика": "Ужасы/Мистика",

        "Детская литература": "Детская",
        "Детская": "Детская",

        "Научная фантастика": "Научная фантастика",
        "Трагедия": "Классика"
    }

    return mapping.get(genre, genre)


def safe_filename(text):
    text = text.replace(" ", "_")
    text = text.replace("/", "_")
    text = text.replace("\\", "_")
    text = re.sub(r"[^\w\-_]", "_", text)
    return text


def build_genre_example(aspects: str):
    if not aspects:
        return ""

    items = []
    for a in aspects.split(","):
        a = a.strip()
        if not a:
            continue
        items.append(
            f'"{a}": {{"mentioned": true, "sentiment": "positive", "score": 1, "confidence": 0.9}}'
        )

    return ",\n    ".join(items)


PROMPT_TEMPLATE = """
Ты — эксперт по многоаспектному анализу тональности отзывов о книгах (Aspect-Based Sentiment Analysis).
Твоя единственная задача — выполнять разметку строго по правилам ниже.

Никаких догадок, интерпретаций, комментариев или текста вне JSON.

ПРАВИЛА:
1. Если аспект не упоминается → mentioned=false, sentiment=null, score=null, confidence=1.0
2. Если упоминается → mentioned=true + sentiment (positive/neutral/negative)
3. НЕЛЬЗЯ угадывать смысл
4. Каждый отзыв анализируется ОТДЕЛЬНО
5. ВСЕ 6 базовых аспектов обязательны
6. Обработать РОВНО 10 отзывов

ВАЖНО:
- каждый отзыв отдельно
- не переносить контекст
- не объединять выводы
- копировать ВСЕ поля без изменений:
  id, source, book_title, book_author, genre, review_text, rating, tags

БАЗОВЫЕ АСПЕКТЫ:
plot, characters, writing_style, emotion, overall_impression, recommendation

ЖАНРОВЫЕ АСПЕКТЫ:
{GENRE_ASPECTS}

ОПРЕДЕЛЕНИЯ:
{GENRE_DEFINITIONS}

ФОРМАТ АСПЕКТА:
{{
  "mentioned": true | false,
  "sentiment": "positive" | "neutral" | "negative" | null,
  "score": 1 | 0 | -1 | null,
  "confidence": 0.0 - 1.0
}}

ПРИМЕР СТРУКТУРЫ:
{{
  "id": 1,
  "source": "...",
  "book_title": "...",
  "book_author": "...",
  "genre": "...",
  "review_text": "...",
  "rating": 5.0,
  "tags": [],
  "base": {{
    "plot": {{"mentioned": true, "sentiment": "positive", "score": 1, "confidence": 0.9}},
    "characters": {{"mentioned": false, "sentiment": null, "score": null, "confidence": 1.0}},
    "writing_style": {{"mentioned": false, "sentiment": null, "score": null, "confidence": 1.0}},
    "emotion": {{"mentioned": true, "sentiment": "positive", "score": 1, "confidence": 0.85}},
    "overall_impression": {{"mentioned": true, "sentiment": "positive", "score": 1, "confidence": 0.9}},
    "recommendation": {{"mentioned": true, "sentiment": "positive", "score": 1, "confidence": 0.95}}
  }},
  "genre_specific": {{
    {GENRE_SPEC_EXAMPLE}
  }}
}}

СТРОГИЕ ОГРАНИЧЕНИЯ:
- НЕЛЬЗЯ ```json
- НЕЛЬЗЯ пояснения
- НЕЛЬЗЯ текст вне JSON
- НЕЛЬЗЯ менять структуру
- НЕЛЬЗЯ менять количество отзывов

ЖАНР: {GENRE}

ВХОД:
{REVIEWS_JSON_ARRAY}

Верни только JSON-массив из 10 объектов.
"""


os.makedirs(PROMPT_DIR, exist_ok=True)


for filename in os.listdir(BATCH_DIR):
    if not filename.endswith(".json"):
        continue

    path = os.path.join(BATCH_DIR, filename)

    with open(path, "r", encoding="utf-8") as f:
        batch = json.load(f)

    genre_raw = batch[0].get("genre", "unknown")
    genre = normalize_genre(genre_raw)

    aspects = GENRE_MAP.get(genre, "")
    definitions = GENRE_DEFINITIONS_MAP.get(genre, "")
    genre_example = build_genre_example(aspects)

    if not aspects:
        print(f"Нет аспектов для жанра: {genre_raw} → {genre}")

    reviews_json = json.dumps(batch, ensure_ascii=False, indent=2)

    prompt = PROMPT_TEMPLATE.format(
        GENRE=genre,
        GENRE_ASPECTS=aspects,
        GENRE_DEFINITIONS=definitions,
        GENRE_SPEC_EXAMPLE=genre_example,
        REVIEWS_JSON_ARRAY=reviews_json
    )

    out_name = safe_filename(filename.replace(".json", ".txt"))
    out_path = os.path.join(PROMPT_DIR, out_name)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(prompt)

print("Все промпты готовы")