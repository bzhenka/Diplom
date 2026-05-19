#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from collections import defaultdict

INPUT_FILE = "cleaned_reviews.json"
OUTPUT_FILE = "cleaned_reviews_final.json"
MIN_REVIEW_LENGTH = 200 

def clean_reviews():
    """Основная функция очистки и обработки отзывов"""
    
    print(f"Входной файл: {INPUT_FILE}")
    print(f"Минимальная длина отзыва: {MIN_REVIEW_LENGTH} символов")
    print("-" * 50)
    
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        reviews = json.load(f)
    
    print(f"Загружено отзывов: {len(reviews)}")
    
    stats_before = {
        "total": len(reviews),
        "with_rating": sum(1 for r in reviews if r.get('rating') is not None and r['rating'] != 'null'),
        "from_labirint": sum(1 for r in reviews if r.get('source') == 'labirint'),
        "from_livelib": sum(1 for r in reviews if r.get('source') == 'livelib'),
        "from_mybook": sum(1 for r in reviews if r.get('source') == 'mybook'),
        "from_yandex": sum(1 for r in reviews if r.get('source') == 'yandex'),
    }
    
    cleaned_reviews = []
    removed_short = 0
    removed_no_text = 0
    
    review_counter = 1
    
    for review in reviews:
        review_text = review.get('review_text_clean', '')
        if not review_text or not isinstance(review_text, str):
            removed_no_text += 1
            continue
        
        if len(review_text.strip()) < MIN_REVIEW_LENGTH:
            removed_short += 1
            continue
        
        cleaned_review = {
            "id": review_counter, 
            "source": review.get('source', 'unknown'),
            "book_title": review.get('book_title', 'unknown'),
            "book_author": review.get('book_author', 'unknown'),
            "genre": review.get('genre', 'unknown'),
            "review_text": review.get('review_text_clean', ''),
            "rating": review.get('rating') if review.get('rating') is not None else None,
            "tags": review.get('tags', [])
        }
        
        cleaned_reviews.append(cleaned_review)
        review_counter += 1  
    
    stats_after = {
        "total": len(cleaned_reviews),
        "with_rating": sum(1 for r in cleaned_reviews if r.get('rating') is not None),
        "from_labirint": sum(1 for r in cleaned_reviews if r.get('source') == 'labirint'),
        "from_livelib": sum(1 for r in cleaned_reviews if r.get('source') == 'livelib'),
        "from_mybook": sum(1 for r in cleaned_reviews if r.get('source') == 'mybook'),
        "from_yandex": sum(1 for r in cleaned_reviews if r.get('source') == 'yandex'),
    }
    
    genre_stats = defaultdict(int)
    for review in cleaned_reviews:
        genre_stats[review['genre']] += 1
    
    print("\nСохраняем обработанные отзывы...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(cleaned_reviews, f, ensure_ascii=False, indent=2)
    
    print("\n" + "=" * 60)
    print("СТАТИСТИКА ОБРАБОТКИ")
    print("=" * 60)
    
    print("\n Удалено отзывов:")
    print(f"   - С пустым текстом: {removed_no_text}")
    print(f"   - Короче {MIN_REVIEW_LENGTH} символов: {removed_short}")
    print(f"   - ВСЕГО удалено: {removed_no_text + removed_short}")
    print(f"   - Осталось отзывов: {stats_after['total']}")
    print(f"   - Было изначально: {stats_before['total']}")
    
    print("\n Распределение по платформам (было → стало):")
    print(f"   - Labirint:  {stats_before['from_labirint']:4d} → {stats_after['from_labirint']:4d}")
    print(f"   - Livelib:   {stats_before['from_livelib']:4d} → {stats_after['from_livelib']:4d}")
    print(f"   - Mybook:    {stats_before['from_mybook']:4d} → {stats_after['from_mybook']:4d}")
    print(f"   - Yandex:    {stats_before['from_yandex']:4d} → {stats_after['from_yandex']:4d}")
    
    print(f"\n Наличие рейтинга:")
    print(f"   - Было с рейтингом: {stats_before['with_rating']}")
    print(f"   - Стало с рейтингом: {stats_after['with_rating']}")
    
    print(f"\n Распределение по жанрам:")
    print("-" * 40)
    for genre, count in sorted(genre_stats.items(), key=lambda x: x[1], reverse=True):
        bar_length = int(count / max(genre_stats.values()) * 30)
        bar = "█" * bar_length
        print(f"   {genre:25} {count:4d} {bar}")
    
    print("\n Результаты:")
    print(f"   - Выходной файл: {OUTPUT_FILE}")
    print(f"   - Количество отзывов: {stats_after['total']}")
    
    print("\n" + "=" * 60)
    
    if cleaned_reviews:
        print("\n ПРИМЕР ОБРАБОТАННОГО ОТЗЫВА:")
        print("-" * 60)
        example = cleaned_reviews[0]
        print(json.dumps(example, ensure_ascii=False, indent=2))
    
    return cleaned_reviews, stats_after, genre_stats

def save_genre_csv(genre_stats):
    import csv
    
    output_csv = "genre_statistics.csv"
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(['Жанр', 'Количество отзывов'])
        for genre, count in sorted(genre_stats.items(), key=lambda x: x[1], reverse=True):
            writer.writerow([genre, count])
    
    print(f"\nСтатистика по жанрам сохранена в: {output_csv}")

if __name__ == "__main__":
    cleaned_reviews, stats, genre_stats = clean_reviews()
    save_genre_csv(genre_stats)