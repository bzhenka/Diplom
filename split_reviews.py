import json
from collections import defaultdict
import os
import re

INPUT_FILE = "cleaned_reviews_final.json"
OUTPUT_DIR = "batches"
BATCH_SIZE = 10

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

grouped = defaultdict(list)

for item in data:
    genre = item.get("genre", "unknown")
    grouped[genre].append(item)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def chunk(lst, size):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]

for genre, items in grouped.items():
    batches = list(chunk(items, BATCH_SIZE))

    for i, batch in enumerate(batches):
        def safe_filename(text):
            text = text.replace(" ", "_")
            text = re.sub(r"[^\w\-]", "_", text)  
            return text
        
        filename = f"{safe_filename(genre)}_batch_{i}.json"
        path = os.path.join(OUTPUT_DIR, filename)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(batch, f, ensure_ascii=False, indent=2)

print("Готово")