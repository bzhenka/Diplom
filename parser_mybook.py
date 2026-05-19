# -*- coding: utf-8 -*-
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time
import json
import random
import os

# ─── НАСТРОЙКИ ────────────────────────────────────────────────
USE_HEADLESS = False
MAX_PAGES = 3
PAUSE_BETWEEN_PAGES = (3, 5)
PAUSE_BETWEEN_BOOKS = (5, 9)

options = webdriver.ChromeOptions()
if USE_HEADLESS:
    options.add_argument("--headless=new")
options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)

# ─── ЧТЕНИЕ books.txt ─────────────────────────────────────────
books_file = "books.txt"
if not os.path.exists(books_file):
    print("❌ books.txt не найден")
    driver.quit()
    exit()

with open(books_file, encoding="utf-8") as f:
    book_urls = [line.strip() for line in f if line.strip() and not line.startswith("#")]

print(f"📚 Найдено книг: {len(book_urls)}")


# ─── ФУНКЦИИ ─────────────────────────────────────────────────

def go_to_reviews_page(book_url):
    try:
        driver.get(book_url)
        time.sleep(4)
        btn = driver.find_element(By.XPATH, "//a[contains(@href, '/reviews')]")
        return btn.get_attribute("href")
    except:
        return book_url.rstrip("/") + "/reviews/"


def expand_reviews():
    buttons = driver.find_elements(By.CSS_SELECTOR, "button.ant-btn.ant-btn-link")
    print(f" 🔍 Кнопок 'показать полностью': {len(buttons)}")
    for btn in buttons:
        try:
            driver.execute_script("arguments[0].click();", btn)
            time.sleep(0.2)
        except:
            pass


def get_title():
    try:
        return driver.find_element(By.TAG_NAME, "h1").text.strip()
    except:
        return "Не определено"


def get_author():
    selectors = ["a[href*='/author/']", "[itemprop='author']", ".author-name"]
    for sel in selectors:
        try:
            return driver.find_element(By.CSS_SELECTOR, sel).text.strip()
        except:
            continue
    return "Не определено"


def get_rating(review_block):
    """Парсинг рейтинга по новому классу kmkgop-3"""
    try:
        # Ищем контейнер рейтинга внутри блока отзыва
        rating_container = review_block.find_element(By.CSS_SELECTOR, ".kmkgop-3")
        
        # Считаем заполненные звёзды (ant-rate-star-full)
        full_stars = rating_container.find_elements(By.CSS_SELECTOR, ".ant-rate-star-full")
        rating = len(full_stars)
        
        return rating if rating > 0 else None
    except:
        # Альтернативный поиск по всему блоку (на случай изменений)
        try:
            full_stars = review_block.find_elements(By.CSS_SELECTOR, ".ant-rate-star-full")
            rating = len(full_stars)
            return rating if rating > 0 else None
        except:
            return None


def parse_reviews(book_title, book_author, review_url):
    reviews = []
    
    selectors = [
        "article",
        "[class*='review']",
        "div.sc-1vvnv60-0",
        ".kmkgop-3",           # добавили на всякий случай
        ".review-card"
    ]
    
    blocks = []
    for sel in selectors:
        blocks = driver.find_elements(By.CSS_SELECTOR, sel)
        if len(blocks) >= 3:
            print(f" 📊 Используем селектор: {sel} → {len(blocks)} блоков")
            break

    for block in blocks:
        try:
            text = block.text.strip()
            if len(text) < 80:
                continue

            rating = get_rating(block)

            reviews.append({
                "book_title": book_title,
                "book_author": book_author,
                "review_url": review_url,
                "rating": rating,        # ← теперь должно быть число 1-5
                "text": text
            })
        except:
            continue

    return reviews


# ─── ОСНОВНОЙ ЦИКЛ ──────────────────────────────────────────
for idx, book_url in enumerate(book_urls, 1):
    print(f"\n{'='*85}")
    print(f"[{idx}/{len(book_urls)}] 📖 {book_url}")

    try:
        reviews_url = go_to_reviews_page(book_url)
        all_reviews = []

        for page in range(1, MAX_PAGES + 1):
            url = f"{reviews_url}?page={page}"
            print(f"\n 📄 Страница {page}/3 → {url}")
            driver.get(url)
            time.sleep(4)

            book_title = get_title()
            book_author = get_author()
            print(f" 📘 {book_title} | {book_author}")

            expand_reviews()
            reviews = parse_reviews(book_title, book_author, reviews_url)

            print(f" ✅ Найдено отзывов: {len(reviews)}")
            all_reviews.extend(reviews)

            time.sleep(random.uniform(*PAUSE_BETWEEN_PAGES))

        # Сохранение
        safe_name = book_url.rstrip("/").split("/")[-2]
        filename = f"mybook_{safe_name}.json"

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(all_reviews, f, ensure_ascii=False, indent=2)

        print(f"💾 Сохранено {len(all_reviews)} отзывов → {filename}")

    except Exception as e:
        print(f"❌ Ошибка: {e}")

    if idx < len(book_urls):
        time.sleep(random.uniform(*PAUSE_BETWEEN_BOOKS))

driver.quit()
print("\n✅ Готово! Рейтинг должен теперь записываться корректно.")