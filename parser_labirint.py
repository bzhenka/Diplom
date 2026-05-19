# -*- coding: utf-8 -*-

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import time
import json
import random
import os

USE_HEADLESS = False
MAX_SHOW_MORE_CLICKS = 30
PAUSE_BETWEEN_BOOKS = (5, 10)

options = webdriver.ChromeOptions()
if USE_HEADLESS:
    options.add_argument("--headless=new")

options.add_argument("user-agent=Mozilla/5.0")

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)


books_file = "books.txt"

if not os.path.exists(books_file):
    driver.quit()
    exit()

book_urls = []
with open(books_file, encoding="utf-8") as f:
    for line in f:
        url = line.strip()
        if url and not url.startswith("#"):
            book_urls.append(url)

print(f"📚 Найдено книг: {len(book_urls)}")


# ─── ЗАГРУЗКА ВСЕХ ОТЗЫВОВ ───────────────────────────────────
def load_all_reviews():
    clicks = 0

    while clicks < MAX_SHOW_MORE_CLICKS:
        try:
            btn = driver.find_element(By.CSS_SELECTOR, "button[class*='_btn_']")
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", btn)
            time.sleep(1)
            driver.execute_script("arguments[0].click();", btn)
            clicks += 1
            print(f"   🔘 Показать еще: {clicks}")
            time.sleep(2)
        except:
            print("   ✅ Все отзывы загружены")
            break


# ─── РАСКРЫТИЕ ОТЗЫВОВ ───────────────────────────────────────
def expand_all_reviews():
    buttons = driver.find_elements(By.CSS_SELECTOR, "button[class*='_btnMore']")
    print(f"   🔍 Кнопок 'развернуть': {len(buttons)}")

    for btn in buttons:
        try:
            driver.execute_script("arguments[0].click();", btn)
            time.sleep(0.2)
        except:
            pass


# ─── ПОЛУЧЕНИЕ НАЗВАНИЯ ──────────────────────────────────────
def get_title():
    try:
        return driver.find_element(By.TAG_NAME, "h1").text.strip()
    except:
        return "Не определено"


# ─── ПОЛУЧЕНИЕ АВТОРА ────────────────────────────────────────
def get_author():
    selectors = [
        "a[href*='/authors/']",
        ".authors a",
        "[itemprop='author']"
    ]

    for sel in selectors:
        try:
            el = driver.find_element(By.CSS_SELECTOR, sel)
            text = el.text.strip()
            if text:
                return text
        except:
            continue

    return "Не определено"


# ─── ПАРСИНГ ОТЗЫВОВ ─────────────────────────────────────────
def parse_reviews(book_url, book_title, book_author):
    reviews = []

    blocks = driver.find_elements(By.CSS_SELECTOR, "[class*='comment'], [class*='review']")
    print(f"   📊 Найдено блоков: {len(blocks)}")

    for block in blocks:
        try:
            # текст
            text = block.text.strip()

            if len(text) < 50:
                continue

            # лайки
            likes = ""
            try:
                like_el = block.find_element(By.CSS_SELECTOR, "[class*='_countLikes']")
                likes = like_el.text.strip()
            except:
                pass

            data = {
                "book_title": book_title,
                "book_author": book_author,
                "review_url": book_url,
                "rating": likes,
                "text": text
            }

            reviews.append(data)

        except:
            continue

    return reviews


# ─── ОСНОВНОЙ ЦИКЛ ──────────────────────────────────────────
for idx, url in enumerate(book_urls, 1):
    print(f"\n{'='*70}")
    print(f"[{idx}/{len(book_urls)}] 📖 {url}")

    try:
        driver.get(url)
        time.sleep(5)

        book_title = get_title()
        book_author = get_author()

        print(f"   📘 Название: {book_title}")
        print(f"   ✍️ Автор: {book_author}")

        # загружаем все отзывы
        load_all_reviews()

        # раскрываем
        expand_all_reviews()

        # парсим
        reviews = parse_reviews(url, book_title, book_author)

        print(f"   ✅ Собрано отзывов: {len(reviews)}")

        # ─── СОХРАНЕНИЕ ─────────────────────────
        safe_name = url.split("/")[-2]
        filename = f"labirint_{safe_name}.json"

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(reviews, f, ensure_ascii=False, indent=2)

        print(f"   💾 Сохранено: {filename}")

    except Exception as e:
        print(f"   ❌ Ошибка: {e}")

    # пауза
    if idx < len(book_urls):
        pause = random.uniform(*PAUSE_BETWEEN_BOOKS)
        print(f"   ⏱ Пауза {pause:.1f} сек")
        time.sleep(pause)


driver.quit()
print("\n✅ Готово!")