# -*- coding: utf-8 -*-

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import urljoin
import time
import json
import random
import re
import os

# ─── НАСТРОЙКИ ────────────────────────────────────────────────
MAX_PAGES = 1              # МАКСИМУМ СТРАНИЦ ДЛЯ СБОРА (измените здесь нужное число)
USE_HEADLESS = False        # True = без окна браузера
PAUSE_BETWEEN_BOOKS = (7, 15)  # мин/макс секунды паузы между книгами

options = webdriver.ChromeOptions()
if USE_HEADLESS:
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1600,900")
options.add_argument("user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36")

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
wait = WebDriverWait(driver, 12)

BASE_URL = "https://www.livelib.ru"

# ─── ЧТЕНИЕ СПИСКА КНИГ ───────────────────────────────────────
books = []
books_file = "books.txt"

if os.path.exists(books_file):
    with open(books_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                book_id = parts[0]
                slug = parts[1]
                books.append((book_id, slug))
    print(f"Найдено {len(books)} книг в {books_file}")
    print(f"Будет собрано до {MAX_PAGES} страниц отзывов на каждую книгу\n")
else:
    print(f"Файл {books_file} не найден → выход")
    driver.quit()
    exit()

if not books:
    print("Нет ни одной книги в списке → выход")
    driver.quit()
    exit()

# ─── ФУНКЦИЯ ДЛЯ ПОИСКА ССЫЛОК НА ОТЗЫВЫ ─────────────────────
def find_review_links_on_page():
    """Ищет все ссылки на отзывы на текущей странице"""
    links = []
    
    try:
        all_links = driver.find_elements(By.TAG_NAME, "a")
        for link in all_links:
            href = link.get_attribute("href")
            if href:
                # Ищем ссылки на отзывы, исключая создание и пагинацию
                if "/review/" in href and "/create/" not in href and "~" not in href:
                    if "#" in href:
                        href = href.split("#")[0]
                    links.append(href)
    except Exception as e:
        print(f"      Ошибка при поиске ссылок: {e}")
    
    return list(set(links))

# ─── ФУНКЦИЯ ДЛЯ ПОИСКА КНОПКИ "ПОКАЗАТЬ ЕЩЕ" ─────────────────
def click_show_more():
    """Пытается найти и нажать кнопку 'Показать еще'"""
    try:
        # Пробуем разные селекторы для кнопки "Показать еще"
        show_more_selectors = [
            "button.btn_show-more",
            "button.show-more",
            "button[onclick*='ll_nextpage']",
            "button:contains('Показать еще')",
            "a:contains('Показать еще')"
        ]
        
        for selector in show_more_selectors:
            try:
                if selector.startswith("button:contains") or selector.startswith("a:contains"):
                    # Для XPath поиска по тексту
                    text = selector.split(":contains('")[1].strip("')")
                    xpath = f"//button[contains(text(), '{text}')] | //a[contains(text(), '{text}')]"
                    btn = driver.find_element(By.XPATH, xpath)
                else:
                    btn = driver.find_element(By.CSS_SELECTOR, selector)
                
                if btn and btn.is_displayed():
                    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", btn)
                    time.sleep(0.5)
                    driver.execute_script("arguments[0].click();", btn)
                    return True
            except:
                continue
        
        return False
    except:
        return False

# ─── ФУНКЦИЯ ДЛЯ ПОЛУЧЕНИЯ АВТОРА ────────────────────────────
def get_author():
    """Пытается найти автора книги разными способами"""
    author_selectors = [
        "a.book-author",
        ".book__author a",
        "a[href^='/author/']",
        ".author-name",
        "[itemprop='author']",
        ".book-page__author a"
    ]
    
    for selector in author_selectors:
        try:
            author_elem = driver.find_element(By.CSS_SELECTOR, selector)
            author = author_elem.text.strip()
            if author and len(author) > 1:
                return author
        except:
            continue
    
    # Если не нашли по селекторам, ищем в h1
    try:
        h1 = driver.find_element(By.TAG_NAME, "h1").text.strip()
        if " — " in h1 or " – " in h1 or " - " in h1:
            parts = re.split(r'[—–-]', h1, maxsplit=1)
            if len(parts) > 1:
                return parts[1].strip()
    except:
        pass
    
    return "Не определено"

# ─── ФУНКЦИЯ ДЛЯ ПОЛУЧЕНИЯ НАЗВАНИЯ ──────────────────────────
def get_title():
    """Пытается найти название книги разными способами"""
    title_selectors = [
        "h1.book__title",
        "h1.book-page__title",
        "h1[itemprop='name']",
        "h1"
    ]
    
    for selector in title_selectors:
        try:
            title_elem = driver.find_element(By.CSS_SELECTOR, selector)
            title = title_elem.text.strip()
            if title:
                # Если в заголовке есть "Отзывы о книге", извлекаем название
                if "отзывы" in title.lower():
                    match = re.search(r'о книге\s+(.+?)(?:\s*[—–-]|$)', title, re.IGNORECASE)
                    if match:
                        return match.group(1).strip()
                return title
        except:
            continue
    
    return "Не определено"

# ─── ОСНОВНОЙ ЦИКЛ ПО КНИГАМ ──────────────────────────────────
for idx, (book_id, slug) in enumerate(books, 1):
    print(f"\n{'═'*70}")
    print(f"[{idx}/{len(books)}] Обрабатываем книгу: {book_id} / {slug}")
    print(f"📖 Будет собрано до {MAX_PAGES} страниц отзывов")
    
    BASE_REVIEWS_LIST_URL = f"https://www.livelib.ru/book/{book_id}/reviews-{slug}"
    reviews = []
    review_urls_set = set()
    
    try:
        # --- 1. Загружаем первую страницу ---
        print(f"   Загружаем: {BASE_REVIEWS_LIST_URL}")
        driver.get(BASE_REVIEWS_LIST_URL)
        time.sleep(5)
        
        # Получаем название и автора
        book_title = get_title()
        book_author = get_author()
        
        print(f"   Название: {book_title}")
        print(f"   Автор:    {book_author}")
        
        # --- 2. Собираем ссылки на отзывы (ограничение MAX_PAGES) ---
        review_links = []
        page_num = 1
        
        while page_num <= MAX_PAGES:
            print(f"\n   📄 Страница {page_num}/{MAX_PAGES}...")
            
            # Прокручиваем для загрузки контента
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
            time.sleep(1.5)
            
            # Собираем ссылки
            new_links = find_review_links_on_page()
            new_unique = [url for url in new_links if url not in review_urls_set]
            
            if new_unique:
                for url in new_unique:
                    review_urls_set.add(url)
                    review_links.append(url)
                print(f"      ✅ Найдено новых ссылок: {len(new_unique)}")
                print(f"      📊 Всего собрано: {len(review_links)}")
            else:
                print(f"      ⚠️ Новых ссылок не найдено на странице {page_num}")
                # Если на текущей странице нет новых ссылок, возможно, достигнут конец
                break
            
            # Если достигли лимита страниц - выходим
            if page_num >= MAX_PAGES:
                print(f"      🛑 Достигнут лимит в {MAX_PAGES} страниц")
                break
            
            # Пытаемся нажать "Показать еще"
            print(f"      🔍 Ищем кнопку 'Показать еще'...")
            if click_show_more():
                print(f"      🔘 Нажали 'Показать еще'")
                page_num += 1
                time.sleep(2)  # Даем время на загрузку новых отзывов
                continue
            
            # Если кнопки нет, пробуем перейти по ссылке на следующую страницу
            try:
                next_page_url = None
                # Ищем ссылку на следующую страницу
                next_links = driver.find_elements(By.CSS_SELECTOR, "a.pagination_page")
                for link in next_links:
                    href = link.get_attribute("href")
                    if href and f"~{page_num + 1}" in href:
                        next_page_url = href
                        break
                
                if next_page_url:
                    print(f"      🔗 Переходим на страницу {page_num + 1}...")
                    driver.get(next_page_url)
                    time.sleep(3)
                    page_num += 1
                else:
                    print(f"      🏁 Кнопка 'Показать еще' и следующие страницы не найдены")
                    break
                    
            except Exception as e:
                print(f"      ❌ Ошибка при переходе: {e}")
                break
        
        print(f"\n   {'='*50}")
        print(f"   📊 ИТОГО: собрано {len(review_links)} уникальных ссылок на отзывы")
        print(f"   📄 Страниц обработано: {page_num}")
        
        if not review_links:
            print("   → Нет ссылок для обработки")
            continue
        
        # --- 3. Парсинг каждого отзыва ---
        print(f"\n   🔍 Начинаем парсинг отзывов...")
        for rev_idx, url in enumerate(review_links, 1):
            print(f"     [{rev_idx}/{len(review_links)}] Парсим отзыв...")
            try:
                driver.get(url)
                time.sleep(2.5 + random.uniform(0.5, 1.5))
                
                data = {
                    "book_title": book_title,
                    "book_author": book_author,
                    "review_url": url,
                    "rating": "",
                    "text": "",
                    "title": ""
                }
                
                # Нажимаем "читать полностью"
                try:
                    more_btn = driver.find_element(By.XPATH, "//button[contains(text(), 'читать полностью')]")
                    driver.execute_script("arguments[0].click();", more_btn)
                    time.sleep(0.5)
                except:
                    pass
                
                # Заголовок
                try:
                    title_elem = driver.find_element(By.CSS_SELECTOR, "h1.lenta-card_title, h1")
                    data["title"] = title_elem.text.strip()
                except:
                    pass
                
                # Рейтинг
                try:
                    rating_elem = driver.find_element(By.CSS_SELECTOR, "span.lenta-card__mymark, span.lenta-card_mymark, [class*='mark']")
                    rating_text = rating_elem.text.strip()
                    digits = re.findall(r'\d+', rating_text)
                    if digits:
                        data["rating"] = digits[0]
                except:
                    pass
                
                # Текст
                text_selectors = [".review__text", ".lenta-card__text", "[itemprop='reviewBody']", ".text", "article"]
                for sel in text_selectors:
                    try:
                        text_elem = driver.find_element(By.CSS_SELECTOR, sel)
                        data["text"] = text_elem.text.strip()
                        if data["text"]:
                            break
                    except:
                        continue
                
                if not data["text"]:
                    data["text"] = "[текст не найден]"
                
                reviews.append(data)
                print(f"        ✓ Рейтинг: {data['rating'] or 'нет'}, текст: {len(data['text'])} симв.")
                
            except Exception as e:
                print(f"        ✗ Ошибка: {str(e)[:60]}")
                continue
        
        # --- 4. Сохранение ---
        if reviews:
            safe_slug = slug.replace("-", "_").replace("/", "_")
            filename = f"reviews_{safe_slug}.json"
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(reviews, f, ensure_ascii=False, indent=2)
            print(f"\n   💾 Сохранено {len(reviews)} отзывов в {filename}")
        else:
            print("   → Отзывов не найдено")
            
    except Exception as e:
        print(f"Критическая ошибка: {e}")
    
    if idx < len(books):
        pause = random.uniform(*PAUSE_BETWEEN_BOOKS)
        print(f"\n   ⏱️ Пауза {pause:.1f} сек перед следующей книгой...")
        time.sleep(pause)

driver.quit()
print("\n✅ Все книги обработаны!")