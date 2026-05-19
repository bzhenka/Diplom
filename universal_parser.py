import json
import os
import re
import csv

def normalize_title(title):
    if not title:
        return ""
    title = str(title)
    title = re.sub(r'\s*:\s*[^:]+$', '', title)
    title = re.sub(r'\s*\(сборник\)\s*|\s*\[сборник\]\s*', '', title, flags=re.IGNORECASE)
    title = re.sub(r'\s+', ' ', title.strip().lower())
    return title

def load_genres(csv_path="genres.csv"):
    genres = {}
    try:
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            print("CSV columns:", reader.fieldnames)
            for row in reader:
                raw_title = (row.get("book_title") or row.get("Название книги") or row.get("title") or "")
                genre = (row.get("genre") or row.get("Жанр") or row.get("genre_ru") or "").strip()
                norm_title = normalize_title(raw_title)
                if norm_title and genre:
                    genres[norm_title] = genre
        print(f"Загружено жанров: {len(genres)}")
    except Exception as e:
        print("Ошибка при загрузке genres.csv:", e)
    return genres

def clean_review(raw, genres_dict):
    cleaned = {
        "review_id": raw.get("review_url", "").split("/")[-1] or None,
        "source": "unknown",
        "book_title": "",
        "book_author": "",
        "genre": None,
        "review_text_clean": "",
        "original_text": raw.get("text", ""),
        "rating": None,
        "tags": [],
        "url": raw.get("review_url", "")
    }

    url = raw.get("review_url", "").lower()
    if "yandex" in url or "tags" in raw:
        cleaned["source"] = "yandex"
    elif "labirint" in url:
        cleaned["source"] = "labirint"
    elif "livelib" in url:
        cleaned["source"] = "livelib"
    elif "mybook" in url:
        cleaned["source"] = "mybook"

    title_raw = str(raw.get("book_title", "")).strip()

    if cleaned["source"] == "livelib":
        title_raw = re.sub(r'^Отзывы о книге\s*', '', title_raw, flags=re.IGNORECASE)
        title_raw = re.sub(r'^Отзывы на книгу\s*', '', title_raw, flags=re.IGNORECASE)
    
    if "\n" in title_raw:
        title_raw = title_raw.split("\n")[0].strip()
    
    if cleaned["source"] == "mybook":
        title_raw = re.sub(r'^Отзывы на книгу\s*«?', '', title_raw, flags=re.IGNORECASE)
        title_raw = re.sub(r'»?$', '', title_raw)
    
    title_raw = re.sub(r'\s*:\s*[^:]+$', '', title_raw)
    title_raw = re.sub(r'\s*\(сборник\)\s*|\s*\[сборник\]\s*', '', title_raw, flags=re.IGNORECASE)
    cleaned["book_title"] = title_raw.strip()

    author = str(raw.get("book_author", "")).strip()
    if author:
        author = re.sub(r'^⭐️+', '', author)
        cleaned["book_author"] = author

    norm_title = normalize_title(cleaned["book_title"])
    cleaned["genre"] = genres_dict.get(norm_title)

    rating_str = None
    if "rating" in raw and raw["rating"] is not None:
        rating_str = str(raw["rating"])
    if not rating_str and "title" in raw:
        match = re.search(r'(\d+(?:\.\d+)?)', str(raw.get("title", "")))
        if match:
            rating_str = match.group(1)

    if rating_str:
        try:
            rating = float(re.sub(r'[^\d.]', '', rating_str))
            if cleaned["source"] == "labirint":
                rating = 5.0
            elif rating > 5:
                rating = rating / 2
            cleaned["rating"] = round(rating, 1)
        except:
            cleaned["rating"] = None

    if "tags" in raw and isinstance(raw["tags"], list):
        cleaned["tags"] = [t.strip() for t in raw["tags"] if isinstance(t, str)]

    text = raw.get("text", "").strip()

    if cleaned["source"] == "labirint":
        patterns = [
            r'^[А-ЯЁ][а-яё\s\.\-]{2,80}\d{1,2}\s+[а-яё]+\s+\d{4}.*?Рецензий.*?\n',
            r'(•\s*Оценок\s*\+\d+.*?\n|•\s*Рейтинг\s*[\+\d]+.*?\n|Рецензий\s*\d+.*?\n|\d+\s*•\s*Рейтинг.*?\n)',
            r'^\s*\d+\s*•\s*',
            r'^\s*\+\d+\s*',
            r'^\s*\d+\s+',
            r'^\s*•\s*'
        ]
        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)

    if "Скрыть" in text:
        text = text.split("Скрыть")[0].strip()
    text = re.sub(r'Свернуть.*$', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'Понравилась рецензия\?\s*Да.*$', '', text, flags=re.IGNORECASE | re.DOTALL)


    text = re.sub(r'^["«]?[^"«\n]{2,100}?["»]?\s*\d+[+/]?\d*\s*/?\d*\s*[+]?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^\s*["«][^"«]+["»]\s*\d+[/+]?\d*\s*', '', text, flags=re.IGNORECASE)

    text = re.sub(r'^\s*•\s*', '', text)
    text = re.sub(r'^\s*\+\d+\s*', '', text)
    text = re.sub(r'^\s*\d+\s*•\s*', '', text)
    text = re.sub(r'^\s*\d+\s+', '', text)
    text = re.sub(r'^\s*•\s*', '', text)

    if text and len(text) > 1 and text[0].islower():
        text = text[0].upper() + text[1:]

    text = re.sub(r'\s+', ' ', text).strip()

    cleaned["review_text_clean"] = text

    return cleaned


if __name__ == "__main__":
    genres_dict = load_genres("genres.csv")

    json_dir = "raw_json"
    all_cleaned = []

    for filename in os.listdir(json_dir):
        if not filename.lower().endswith(".json"):
            continue
        filepath = os.path.join(json_dir, filename)
        
        try:
            with open(filepath, encoding="utf-8") as f:
                data = json.load(f)
            
            if isinstance(data, list):
                reviews = data
            elif isinstance(data, dict):
                reviews = data.get("reviews") or data.get("items") or [data]
            else:
                reviews = [data]

            for review in reviews:
                cleaned = clean_review(review, genres_dict)
                all_cleaned.append(cleaned)

        except Exception as e:
            print(f"Ошибка при обработке {filename}: {e}")

    with open("cleaned_reviews.json", "w", encoding="utf-8") as f:
        json.dump(all_cleaned, f, ensure_ascii=False, indent=2)

    print(f"\nГотово! Обработано отзывов: {len(all_cleaned)}")
    print(f"Жанры присвоены: {sum(1 for r in all_cleaned if r['genre'])} из {len(all_cleaned)}")
    print("Файл сохранён: cleaned_reviews.json")