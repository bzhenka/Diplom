# -*- coding: utf-8 -*-

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time
import json
import random
import re
import os


MAX_REVIEWS = 20           
USE_HEADLESS = False      
PAUSE_BETWEEN_BOOKS = (7, 15) 
SCROLL_PAUSE = 2           

options = webdriver.ChromeOptions()
if USE_HEADLESS:
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1600,900")
options.add_argument("user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36")
options.add_argument("--disable-blink-features=AutomationControlled")
options.add_experimental_option("excludeSwitches", ["enable-automation"])
options.add_experimental_option('useAutomationExtension', False)

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
wait = WebDriverWait(driver, 12)

books = []
books_file = "books_yandex.txt"

if os.path.exists(books_file):
    with open(books_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            if line.startswith("http"):
                match = re.search(r'/books/([A-Za-z0-9]+)', line)
                if match:
                    books.append(match.group(1))
            else:
                books.append(line)
    
    print(f"Найдено {len(books)} книг в {books_file}")
    print(f"Будет собрано до {MAX_REVIEWS} отзывов на каждую книгу\n")
else:
    print(f"Файл {books_file} не найден → выход")
    driver.quit()
    exit()

def get_author():
    author_selectors = [
        "[data-testid='book-authors']",
        "a[href*='/author/']",
        "[class*='author']",
    ]
    for selector in author_selectors:
        try:
            author_elem = driver.find_element(By.CSS_SELECTOR, selector)
            author = author_elem.text.strip()
            if author:
                author = re.sub(r'^Автор[:]?\s*', '', author)
                return author
        except:
            continue
    return "Не определено"

# ─── ФУНКЦИЯ ДЛЯ ПОЛУЧЕНИЯ НАЗВАНИЯ ──────────────────────────
def get_title():
    title_selectors = [
        "h1[data-testid='book-title']",
        "h1[class*='title']",
        "h1"
    ]
    for selector in title_selectors:
        try:
            title_elem = driver.find_element(By.CSS_SELECTOR, selector)
            title = title_elem.text.strip()
            if title:
                return title
        except:
            continue
    return "Не определено"

def get_all_review_blocks():
    """Возвращает все блоки с отзывами на странице"""
    try:
        blocks = driver.find_elements(By.CSS_SELECTOR, "div[class*='ImpressionSnippet_content']")
        
        review_blocks = []
        for block in blocks:
            try:
                text_elem = block.find_element(By.CSS_SELECTOR, "span[class*='Typography_typography'][class*='TextM16Regular']")
                if text_elem and text_elem.text.strip():
                    review_blocks.append(block)
            except:
                continue
        return review_blocks
    except Exception as e:
        print(f"      Ошибка при поиске блоков: {e}")
        return []

def load_all_reviews():
    """Прокручивает страницу для загрузки всех отзывов"""
    last_height = driver.execute_script("return document.body.scrollHeight")
    no_new_reviews_count = 0
    max_scroll_attempts = 30
    
    while no_new_reviews_count < 5 and len(get_all_review_blocks()) < MAX_REVIEWS:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SCROLL_PAUSE)
        
        new_height = driver.execute_script("return document.body.scrollHeight")
        
        if new_height == last_height:
            no_new_reviews_count += 1
        else:
            no_new_reviews_count = 0
        
        last_height = new_height
        
        current_count = len(get_all_review_blocks())
        print(f"      Загружено отзывов: {current_count}")
        
        if current_count >= MAX_REVIEWS:
            print(f"      Достигнуто {MAX_REVIEWS} отзывов, останавливаем загрузку")
            break

def get_reviews_from_page(max_reviews=MAX_REVIEWS):
    """Собирает отзывы с текущей страницы"""
    reviews = []
    review_blocks = get_all_review_blocks()
    
    print(f"      Найдено блоков с отзывами: {len(review_blocks)}")
    
    for block in review_blocks[:max_reviews]:
        try:
            tags = []
            try:
                emotions_div = block.find_element(By.CSS_SELECTOR, "div[class*='ImpressionSnippet_emotions']")
                tag_elements = emotions_div.find_elements(By.CSS_SELECTOR, "span")
                for tag in tag_elements:
                    tag_text = tag.text.strip()
                    if tag_text:
                        tags.append(tag_text)
            except:
                pass
            
            text = ""
            try:
                text_elem = block.find_element(By.CSS_SELECTOR, "span[class*='Typography_typography'][class*='TextM16Regular']")
                text = text_elem.text.strip()
            except:
                try:
                    text_elem = block.find_element(By.CSS_SELECTOR, "[class*='Typography_typography']")
                    text = text_elem.text.strip()
                except:
                    continue
            
            if text:
                reviews.append({
                    "tags": tags,
                    "text": text
                })
                
        except Exception as e:
            print(f"        Ошибка при парсинге блока: {e}")
            continue
    
    return reviews

for idx, book_id in enumerate(books, 1):
    print(f"\n{'═'*70}")
    print(f"[{idx}/{len(books)}] Обрабатываем книгу ID: {book_id}")
    print(f"📖 Будет собрано до {MAX_REVIEWS} отзывов")
    
    try:
        # --- 1. Загружаем страницу книги ---
        book_url = f"https://books.yandex.ru/books/{book_id}"
        print(f"   Загружаем страницу книги: {book_url}")
        driver.get(book_url)
        time.sleep(4)
        
        book_title = get_title()
        book_author = get_author()
        
        print(f"   Название: {book_title}")
        print(f"   Автор:    {book_author}")
        
        # --- 2. Переходим на страницу отзывов ---
        reviews_url = f"https://books.yandex.ru/books/{book_id}/impressions"
        print(f"   Переходим на страницу отзывов: {reviews_url}")
        driver.get(reviews_url)
        time.sleep(3)
        
        # --- 3. Загружаем отзывы прокруткой ---
        print(f"\n   🔍 Загружаем отзывы...")
        load_all_reviews()
        
        # --- 4. Парсим отзывы ---
        print(f"\n   🔍 Парсим отзывы...")
        reviews_data = get_reviews_from_page(MAX_REVIEWS)
        
        print(f"\n   {'='*50}")
        print(f"   📊 ИТОГО: собрано {len(reviews_data)} отзывов")
        
        if not reviews_data:
            print("   → Нет отзывов для обработки")
            continue
        
        # --- 5. Формируем итоговый результат ---
        final_reviews = []
        for review in reviews_data:
            final_reviews.append({
                "book_title": book_title,
                "book_author": book_author,
                "review_url": reviews_url,
                "tags": review["tags"],
                "text": review["text"]
            })
        
        # --- 6. Сохранение ---
        filename = f"yandex_reviews_{book_id}.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(final_reviews, f, ensure_ascii=False, indent=2)
        print(f"\n   💾 Сохранено {len(final_reviews)} отзывов в {filename}")
        
        if final_reviews:
            print(f"\n   📝 Пример отзыва:")
            print(f"      Теги: {final_reviews[0]['tags']}")
            print(f"      Текст: {final_reviews[0]['text'][:150]}...")
            
    except Exception as e:
        print(f"   ❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
    
    if idx < len(books):
        pause = random.uniform(*PAUSE_BETWEEN_BOOKS)
        print(f"\n   ⏱️ Пауза {pause:.1f} сек перед следующей книгой...")
        time.sleep(pause)

driver.quit()
print("\n✅ Все книги обработаны!")