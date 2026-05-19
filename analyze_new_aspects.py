#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Set

INPUT_FILE = "cleaned_reviews_final.json"
MIN_MENTIONS = 5 

NEW_ASPECTS = {
    "Фэнтези": {
        "worldbuilding": {
            "keywords": ["мир", "вселенная", "миростроение", "лор", "география", "сеттинг", "окружение"],
            "original": "worldbuilding"
        },
        "magic_system": {   
            "keywords": ["магия", "магическая система", "заклинания", "волшебство", "правила магии", "магические законы", "сила магии"],
            "original": "magic_system (магическая система)"
        }
    },
    "Детектив / Триллер": {
        "investigation": {
            "keywords": ["расследование", "детектив", "сыщик", "улики", "доказательства", "логика", "дедукция"],
            "original": "investigation"
        },
        "crime_villain": {
            "keywords": ["преступление", "убийство", "злодей", "маньяк", "преступник", "мотив", "злоумышленник"],
            "original": "crime_villain"
        },
        "tension": {   
            "keywords": ["напряжение", "саспенс", "тревога", "накал", "нервно", "держит в напряжении", "неизвестность"],
            "original": "tension (напряжение)"
        }
    },
    "Романтика": {
        "love_story": {
            "keywords": ["любовь", "романтика", "отношения", "чувства", "влюбленность", "пара"],
            "original": "love_story"
        },
        "tenderness": {
            "keywords": ["нежно", "трогательно", "душевно", "тепло", "трепет", "мило"],
            "original": "tenderness"
        },
        "chemistry": {
            "keywords": ["химия", "искра", "притяжение", "совместимость", "взаимодействие", "динамика"],
            "original": "chemistry (химия между персонажами)"
        }
    },
    "Классика": {
        "depth": {
            "keywords": ["глубина", "смысл", "философия", "подтекст", "символизм", "вечные темы", "актуально"],
            "original": "depth"
        },
        "language_style": {
            "keywords": ["язык", "слог", "стиль", "проза", "описания", "диалоги", "монологи"],
            "original": "language_style"
        },
        "philosophy": {   
            "keywords": ["философия", "философский", "смысл жизни", "экзистенциальный", "мировоззрение", "размышления"],
            "original": "philosophy (философия)"
        }
    },
    "Детская литература": {
        "illustrations": {
            "keywords": ["иллюстрации", "картинки", "рисунки", "оформление", "красочная", "яркая"],
            "original": "illustrations"
        },
        "technical_quality": {
            "keywords": ["печать", "бумага", "обложка", "шрифт", "качество", "переплет"],
            "original": "technical_quality"
        },
        "educational_value": {
            "keywords": ["поучительно", "мораль", "урок", "воспитывает", "доброта", "честность", "обучает", "познавательно"],
            "original": "educational_value (поучительность)"
        },
        "fun": {
            "keywords": ["весело", "интересно", "увлекательно", "захватывает", "смешно", "забавно", "юмор"],
            "original": "fun (интерес/веселье)"
        },
        "age_appropriateness": {
            "keywords": ["возраст", "для детей", "для какого возраста", "ребенку", "подходит", "ранний возраст"],
            "original": "age_appropriateness (соответствие возрасту)"
        }
    },
    "Нон-фикшн": {
        "recommendation": {
            "keywords": ["рекомендую", "советую", "стоит прочитать", "обязателен", "must read"],
            "original": "recommendation"
        },
        "readability": {
            "keywords": ["читается легко", "скучно", "вода", "сухо", "живо", "увлекательно", "легко"],
            "original": "readability"
        },
        "practical_value": {
            "keywords": ["полезно", "практично", "применить", "использовать", "советы", "инструменты", "техники"],
            "original": "practical_value (практическая ценность)"
        },
        "new_insights": {
            "keywords": ["узнал", "открытие", "новое знание", "инсайт", "прорыв", "по-новому", "переосмыслил"],
            "original": "new_insights (новые идеи/инсайты)"
        },
        "author_credibility": {
            "keywords": ["автор эксперт", "компетентен", "разбирается", "опыт", "квалификация", "доверие", "специалист"],
            "original": "author_credibility (экспертность автора)"
        },
        "usefulness": {  
            "keywords": ["полезность", "применимость", "ценность", "помог", "пригодилось", "эффективно", "результат"],
            "original": "usefulness (полезность)"
        }
    },
    "Трагедия": {
        "emotional_impact": {
            "keywords": ["слезы", "боль", "страдание", "душераздирающе", "сердце разрывается", "трагедия", "горечь"],
            "original": "emotional_impact"
        },
        "depth": {  
            "keywords": ["глубина", "смысл", "философия", "подтекст", "символизм", "вечные темы"],
            "original": "depth (глубина)"
        },
        "philosophy": {  
            "keywords": ["философия", "философский", "смысл жизни", "экзистенциальный", "мировоззрение", "размышления"],
            "original": "philosophy (философия)"
        }
    },
    "Ужасы / Мистика": {
        "horror_elements": {
            "keywords": ["хоррор", "кровь", "монстры", "ужас", "кошмар", "жуткий", "мерзость"],
            "original": "horror_elements"
        },
        "fear_atmosphere": {
            "keywords": ["страшно", "жутко", "атмосфера", "мурашки", "холодок", "нервно", "тревожно", "напряженно"],
            "original": "fear_atmosphere"
        },
        "atmosphere": {   
            "keywords": ["атмосфера", "настроение", "мрачная", "гнетущая", "мистическая", "жуткая атмосфера", "окружение"],
            "original": "atmosphere (атмосфера)"
        },
        "scare_factor": {   
            "keywords": ["страх", "испуг", "пугающе", "жутковато", "напугало", "крипота", "кошмарно", "мурашки по коже"],
            "original": "scare_factor (фактор страха)"
        }
    },
    "Научная фантастика": {
        "future_world": {
            "keywords": ["будущее", "технологии", "космос", "планеты", "футуристично", "киберпанк"],
            "original": "future_world"
        },
        "ideas": {
            "keywords": ["идея", "концепция", "гипотеза", "допущение", "задумка", "мысль", "новаторский"],
            "original": "ideas (идеи/концепции)"
        },
        "scientific_plausibility": {
            "keywords": ["научно", "реалистично", "правдоподобно", "обоснованно", "логично", "достоверно", "физика"],
            "original": "scientific_plausibility (научная достоверность)"
        },
        "worldbuilding": {
            "keywords": ["мир", "вселенная", "общество", "устройство", "система", "локальное", "уклад"],
            "original": "worldbuilding (миростроение)"
        },
        "plausibility": {   
            "keywords": ["правдоподобие", "реалистичность", "вероятность", "убедительность", "достоверность"],
            "original": "plausibility (правдоподобие)"
        }
    },
    "Young Adult": {
        "teen_issues": {
            "keywords": ["подросток", "школа", "дружба", "первая любовь", "сепарация", "буллинг", "травля"],
            "original": "teen_issues"
        },
        "coming_of_age": {
            "keywords": ["взросление", "становление", "повзрослел", "вырос", "изменился", "развитие личности"],
            "original": "coming_of_age (взросление)"
        },
        "identity": {
            "keywords": ["самопринятие", "идентичность", "кто я", "поиск себя", "самоопределение", "личность"],
            "original": "identity (идентичность/самопринятие)"
        },
        "empowerment": {
            "keywords": ["сила", "уверенность", "преодоление", "справился", "поверил в себя", "вдохновляет"],
            "original": "empowerment (расширение прав/вдохновение)"
        },
        "pacing": {   
            "keywords": ["темп", "ритм", "динамика", "скорость повествования", "не затянуто", "живой сюжет", "размеренность"],
            "original": "pacing (темп повествования)"
        },
        "relatability": {   
            "keywords": ["близко", "понятно", "узнаю себя", "ассоциирую", "жизненно", "созвучно", "эмпатия", "отклик"],
            "original": "relatability (близость читателю)"
        }
    }
}

def load_reviews():
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        reviews = json.load(f)
    print(f"Загружено отзывов: {len(reviews)}")
    return reviews

def analyze_new_aspects(reviews):
    
    results = {}
    genre_review_counts = defaultdict(int)
    
    for review in reviews:
        genre = review.get('genre', 'unknown')
        genre_review_counts[genre] += 1
    
    for genre, aspects in NEW_ASPECTS.items():
        print(f"\n{'─' * 60}")
        print(f"📚 ЖАНР: {genre}")
        print(f"   Всего отзывов: {genre_review_counts.get(genre, 0)}")
        print()
        
        genre_results = []
        
        for aspect_id, aspect_data in aspects.items():
            keywords = aspect_data["keywords"]
            original_name = aspect_data["original"]
            
            mentions = 0
            examples = []
            
            for review in reviews:
                if review.get('genre') != genre:
                    continue
                
                text = review.get('review_text', '').lower()
                
                for keyword in keywords:
                    if keyword in text:
                        mentions += 1
                        if len(examples) < 3:
                            examples.append({
                                'id': review.get('id'),
                                'text': review.get('review_text', '')[:150] + '...'
                            })
                        break
            
            percentage = (mentions / genre_review_counts.get(genre, 1)) * 100 if genre_review_counts.get(genre, 0) > 0 else 0
            
            if percentage >= 30:
                grade = "ОТЛИЧНО"
                recommendation = "Оставить"
            elif percentage >= 15:
                grade = "ХОРОШО"
                recommendation = "Можно оставить"
            elif percentage >= 5:
                grade = "СРЕДНЕ"
                recommendation = "На грани"
            else:
                grade = "СЛАБО"
                recommendation = "Исключить или объединить"
            
            genre_results.append({
                'aspect_id': aspect_id,
                'aspect_name': original_name,
                'mentions': mentions,
                'percentage': percentage,
                'grade': grade,
                'recommendation': recommendation,
                'examples': examples
            })
            
            # Вывод
            bar = "█" * int(percentage / 2)
            print(f"   {aspect_id:25}")
            print(f"      {original_name}")
            print(f"      Упоминаний: {mentions:3d} / {genre_review_counts.get(genre, 0):3d} ({percentage:5.1f}%) {bar}")
            print(f"      Оценка: {grade}")
            print(f"      Рекомендация: {recommendation}")
            if examples:
                print(f"      Пример: {examples[0]['text'][:80]}...")
            print()
        
        results[genre] = genre_results
    
    return results, genre_review_counts

def compare_with_original_aspects(results, genre_review_counts):
    """Сравнивает новые аспекты с оригинальными и дает финальную рекомендацию"""
    
    print("\n" + "=" * 70)
    print("СРАВНИТЕЛЬНЫЙ АНАЛИЗ И ФИНАЛЬНЫЕ РЕКОМЕНДАЦИИ")
    print("=" * 70)
    
    final_recommendations = {}
    
    for genre, aspects_results in results.items():
        print(f"\n{'─' * 60}")
        print(f"🎯 {genre}")
        print(f"{'─' * 60}")
        
        sorted_aspects = sorted(aspects_results, key=lambda x: x['percentage'], reverse=True)
        
        print("\n   Аспекты в порядке релевантности:")
        for i, asp in enumerate(sorted_aspects, 1):
            print(f"   {i}. {asp['aspect_name']:35} {asp['percentage']:5.1f}%  {asp['grade']}")
        
        top_aspects = [asp for asp in sorted_aspects if asp['percentage'] >= 10]
        final_recommendations[genre] = top_aspects[:3]  # топ-3 аспекта
        
        print(f"\n  Рекомендуется добавить (>=10%):")
        if top_aspects:
            for asp in top_aspects[:3]:
                print(f"      • {asp['aspect_name']} ({asp['percentage']:.1f}%)")
        else:
            print(f"      • Нет аспектов с достаточной встречаемостью")
            print(f"      • Возможно, использовать базовые аспекты")
    
    return final_recommendations

def generate_csv_report(results, genre_review_counts):
    """Генерирует CSV отчет для дальнейшего анализа"""
    import csv
    
    output_file = "new_aspects_analysis.csv"
    
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(['Жанр', 'Аспект', 'Упоминаний', 'Всего отзывов', 'Процент', 'Оценка', 'Рекомендация'])
        
        for genre, aspects_results in results.items():
            for asp in aspects_results:
                writer.writerow([
                    genre,
                    asp['aspect_name'],
                    asp['mentions'],
                    genre_review_counts.get(genre, 0),
                    f"{asp['percentage']:.1f}%",
                    asp['grade'],
                    asp['recommendation']
                ])
    
    print(f"\n📁 Детальный отчет сохранен в: {output_file}")

def main():
    print("=" * 70)
    print("🔍 АНАЛИЗ НОВЫХ АСПЕКТОВ, ПРЕДЛОЖЕННЫХ МОДЕЛЬЮ (РАСШИРЕННАЯ ВЕРСИЯ)")
    print("=" * 70)
    
    reviews = load_reviews()
    
    results, genre_counts = analyze_new_aspects(reviews)
    
    final_recs = compare_with_original_aspects(results, genre_counts)
    
    generate_csv_report(results, genre_counts)
    
    print("\n" + "=" * 70)
    print("ИТОГОВЫЕ РЕКОМЕНДАЦИИ ПО АСПЕКТАМ")
    print("=" * 70)
    
    print("\nАСПЕКТЫ, КОТОРЫЕ СТОИТ ОСТАВИТЬ (встречаемость >15%):")
    print("-" * 50)
    for genre, aspects in results.items():
        good_aspects = [asp for asp in aspects if asp['percentage'] >= 15]
        if good_aspects:
            print(f"\n   {genre}:")
            for asp in good_aspects:
                print(f"      • {asp['aspect_name']} ({asp['percentage']:.1f}%)")
    
    print("\nАСПЕКТЫ, КОТОРЫЕ СТОИТ ИСКЛЮЧИТЬ (встречаемость <5%):")
    print("-" * 50)
    for genre, aspects in results.items():
        bad_aspects = [asp for asp in aspects if asp['percentage'] < 5 and asp['percentage'] > 0]
        if bad_aspects:
            print(f"\n   {genre}:")
            for asp in bad_aspects:
                print(f"      • {asp['aspect_name']} ({asp['percentage']:.1f}%)")
    
    print("\nАСПЕКТЫ, КОТОРЫЕ НЕ ВСТРЕТИЛИСЬ ВООБЩЕ:")
    print("-" * 50)
    for genre, aspects in results.items():
        zero_aspects = [asp for asp in aspects if asp['mentions'] == 0]
        if zero_aspects:
            print(f"\n   {genre}:")
            for asp in zero_aspects:
                print(f"      • {asp['aspect_name']}")

if __name__ == "__main__":
    main()