import json
from collections import defaultdict, Counter

with open('deepseek_aspects_reviews.json', 'r', encoding='utf-8') as f:
    reviews = json.load(f)

aspect_counter = defaultdict(lambda: defaultdict(int))

genre_counter = Counter()

book_counter = Counter()

source_counter = Counter()

source_books = defaultdict(set) 

base_aspects = ['plot', 'characters', 'writing_style', 'emotion', 'overall_impression', 'recommendation']

for review in reviews:
    genre = review.get('genre')
    if genre:
        genre_counter[genre] += 1

    book_key = (review.get('book_title', 'Unknown'), review.get('book_author', 'Unknown'))
    book_counter[book_key] += 1

    source = review.get('source')
    if source:
        source_counter[source] += 1
        source_books[source].add(book_key) 

    base = review.get('base', {})
    for aspect in base_aspects:
        info = base.get(aspect, {})
        if info.get('mentioned') and info.get('sentiment'):
            sentiment = info['sentiment']
            aspect_counter[aspect][sentiment] += 1

    genre_spec = review.get('genre_specific', {})
    for aspect, info in genre_spec.items():
        if info.get('mentioned') and info.get('sentiment'):
            sentiment = info['sentiment']
            aspect_counter[aspect][sentiment] += 1

print("=== 1. Статистика по аспектам (positive/negative/neutral/mixed) ===\n")
for aspect, sentiments in sorted(aspect_counter.items()):
    stats = [f"{sent}: {sentiments.get(sent, 0)}" for sent in ['positive', 'negative', 'neutral', 'mixed']]
    print(f"{aspect}: " + ", ".join(stats))

print("\n=== 2. Количество отзывов по жанрам ===\n")
for genre, count in genre_counter.most_common():
    print(f"{genre}: {count}")

print("\n=== 3. Количество отзывов по книгам (первые 20) ===\n")
for (title, author), count in book_counter.most_common(20):
    print(f"«{title}» — {author}: {count} отзывов")

print("\n=== 4. Статистика по источникам (отзывы и уникальные книги) ===\n")
for source in sorted(source_counter.keys()):
    reviews_count = source_counter[source]
    unique_books = len(source_books[source])
    print(f"{source}: {reviews_count} отзывов, {unique_books} уникальных книг")

print("\n=== 5. Самые длинные отзывы (по количеству символов) ===\n")
reviews_with_len = [(len(review.get('review_text', '')), idx, review) for idx, review in enumerate(reviews)]
reviews_with_len.sort(reverse=True)

top_n = 10
for i, (length, idx, review) in enumerate(reviews_with_len[:top_n], 1):
    book_title = review.get('book_title', 'Unknown')
    author = review.get('book_author', 'Unknown')
    review_id = review.get('id', idx)
    preview = review.get('review_text', '')[:150].replace('\n', ' ')
    print(f"{i}. ID: {review_id} | «{book_title}» — {author} | Длина: {length} симв.")
    print(f"   Начало: {preview}...\n")

avg_len = sum(length for length, _, _ in reviews_with_len) / len(reviews_with_len)
print(f"\nСредняя длина отзыва: {avg_len:.1f} символов")

print("\n=== 6. Общая статистика по книгам и отзывам ===\n")
print(f"Всего отзывов в файле: {len(reviews)}")
print(f"Всего уникальных книг (без учёта источника): {len(book_counter)}")