# -*- coding: utf-8 -*-
import json
from collections import defaultdict
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
import spacy
from spacy.matcher import DependencyMatcher
import random
from sklearn.metrics import accuracy_score 

nlp = spacy.load("ru_core_news_sm")


def load_rusentilex(file_path="rusentilex_polarity.tsv"):
    polarity = {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            next(f) 
            for line in f:
                if line.strip():
                    token, pol_str = line.strip().split("\t")
                    polarity[token] = int(pol_str)
        print(f"✓ RuSentiLex загружен: {len(polarity)} записей")
    except Exception as e:
        print(f"✗ Ошибка загрузки RuSentiLex: {e}")
    return polarity

RUSENTILEX = load_rusentilex()


base_aspect_keywords = {
    "plot": ["сюжет", "история", "повествование", "финал", "концовка", "развязка", "кульминация", "интрига", "поворот", "клиффхэнгер", "темп", "ритм", "динамика", "затянутость", "водянистость"],
    "characters": ["персонаж", "герой", "героиня", "образ", "характер", "проработка", "мотивация", "арка"],
    "writing_style": ["стиль", "слог", "язык", "проза", "описание", "диалог", "юмор", "ирония", "сатира", "метафора"],
    "emotion": ["эмоция", "чувство", "послевкусие", "мурашки", "слезы", "трогает", "растрогал", "восторг"],
    "overall_impression": ["в целом", "общее впечатление", "шедевр", "многослойный", "грандиозный", "феномен", "впечатлило", "понравилось", "разочаровало"],
    "recommendation": ["рекомендую", "стоит читать", "обязательно", "советую", "настоятельно рекомендую", "не рекомендую"]
}

ASPECT_VERBS = {
    "plot": ["на одном дыхании", "не могла оторваться", "прочитала залпом", "держит в напряжении", "захватывает"],
    "characters": ["сопереживала", "верила", "раздражал", "бесят", "понравился", "запомнился"],
    "writing_style": ["написано мастерски", "богат образами", "легко читается", "тяжело читается"],
    "emotion": ["мурашки", "довел до слез", "тронул до глубины", "рыдала", "ком в горле"]
}

genre_aspect_keywords = {
    "Классика": {
        "depth": ["глубина", "многослойный", "многогранный", "пласты", "символизм", "подтекст", "глубоко", "много смыслов"],
        "philosophy": ["философия", "вечные вопросы", "добро и зло", "смысл жизни", "мораль", "человеческая природа"]
    },
    "Научная фантастика": {
        "ideas": ["идея", "концепция", "оригинальная идея", "смелая идея"],
        "plausibility": ["правдоподобно", "реалистично", "убедительно"]
    },
    "Young Adult": {
        "pacing": ["темп", "динамика", "читается легко", "затянуто"],
        "relatability": ["узнаваемо", "близко", "откликается", "про меня"]
    }
}

def lemmatize_keywords(d):
    lemmatized = {}
    for aspect, words in d.items():
        lemmatized[aspect] = set()
        for w in words:
            doc = nlp(w.lower())
            lemmatized[aspect].add(" ".join(t.lemma_ for t in doc if not t.is_punct))
    return lemmatized

BASE_ASPECT_LEMMAS = lemmatize_keywords(base_aspect_keywords)
GENRE_ASPECT_LEMMAS = {g: lemmatize_keywords(aspects) for g, aspects in genre_aspect_keywords.items()}


matcher = DependencyMatcher(nlp.vocab)
patterns = {
    "ASPECT_AMOD": [[{"RIGHT_ID": "aspect", "RIGHT_ATTRS": {"POS": "NOUN"}},
                     {"LEFT_ID": "aspect", "REL_OP": ">", "RIGHT_ID": "opinion", "RIGHT_ATTRS": {"DEP": "amod", "POS": "ADJ"}}]],
    "ASPECT_ACOMP": [[{"RIGHT_ID": "aspect", "RIGHT_ATTRS": {"POS": "NOUN", "DEP": "nsubj"}},
                      {"LEFT_ID": "aspect", "REL_OP": ">", "RIGHT_ID": "cop", "RIGHT_ATTRS": {"POS": "AUX", "LEMMA": {"IN": ["быть", "стать"]}}},
                      {"LEFT_ID": "cop", "REL_OP": ">", "RIGHT_ID": "opinion", "RIGHT_ATTRS": {"DEP": "acomp", "POS": "ADJ"}}]],
}
for name, pattern_list in patterns.items():
    matcher.add(name, pattern_list)


def detect_aspects_clean(text, aspect_lemmas, use_implicit_verbs=False, use_contrast=False):
    """
    Детектирует только аспекты, переданные в aspect_lemmas.
    Дополнительные правила (implicit verbs, contrast) включаются только флагами.
    """
    if not text or not aspect_lemmas:
        return {}
    doc = nlp(text.lower())
    aspect_scores = defaultdict(list)
    sentences = list(doc.sents)
    contrast_words = {"но", "однако", "зато", "хотя", "тем не менее"}

    for sent_idx, sent in enumerate(sentences):
        sent_doc = nlp(sent.text)
        sent_lower = sent.text.lower()
        is_final = sent_idx >= len(sentences) * 0.65

        matches = matcher(sent_doc)
        for match_id, token_ids in matches:
            tokens = [sent_doc[t] for t in token_ids]
            for token in tokens:
                lemma = token.lemma_.lower()
                pol = RUSENTILEX.get(lemma, 0)
                if pol != 0:
                    negated = any(c.dep_ == "neg" for c in token.children)
                    score = -pol if negated else pol
                    weight = 1.9 if is_final else 1.5
                    for asp in aspect_lemmas:
                        if any(k in lemma or k in token.text for k in aspect_lemmas[asp]):
                            aspect_scores[asp].append(score * weight)

        for aspect, lemmas_set in aspect_lemmas.items():
            for token in sent_doc:
                if any(k in token.lemma_.lower() or k in token.text.lower() for k in lemmas_set):
                    base_weight = 1.1 if is_final else 0.7
                    if aspect in ["emotion", "overall_impression"]:
                        base_weight *= 0.75
                    aspect_scores[aspect].append(base_weight)

                    for child in list(token.children) + [token.head]:
                        if child.pos_ in ("ADJ", "VERB", "ADV"):
                            pol = RUSENTILEX.get(child.lemma_.lower(), 0)
                            if pol != 0:
                                negated = any(c.dep_ == "neg" for c in child.children)
                                score = -pol if negated else pol
                                weight = 2.0 if is_final else 1.5
                                aspect_scores[aspect].append(score * weight)

        if use_implicit_verbs:
            for aspect, verbs in ASPECT_VERBS.items():
                if aspect not in aspect_lemmas:
                    continue
                for v in verbs:
                    if v in sent_lower:
                        score = 1.6 if "затя" not in v else -1.3
                        weight = 1.8 if is_final else 1.3
                        aspect_scores[aspect].append(score * weight)

        if use_contrast:
            if any(cw in sent_lower for cw in contrast_words):
                if "overall_impression" in aspect_lemmas:
                    aspect_scores["overall_impression"].append(1.0)
                if "emotion" in aspect_lemmas:
                    aspect_scores["emotion"].append(0.8)

    results = {}
    for aspect in aspect_lemmas:
        scores = aspect_scores.get(aspect, [])
        if scores:
            total = sum(scores)
            sentiment = "positive" if total > 0.18 else "negative" if total < -0.18 else "neutral"
            confidence = min(0.60 + abs(total) * 0.12, 0.92)
            results[aspect] = {"mentioned": True, "sentiment": sentiment, "score": round(total, 2), "confidence": round(confidence, 2)}
        else:
            results[aspect] = {"mentioned": False, "sentiment": None, "score": None, "confidence": 1.0}
    return results

def encode(x):
    if not isinstance(x, dict) or not x.get("mentioned", False):
        return 0
    s = x.get("sentiment")
    if s == "positive": return 1
    if s == "negative": return 2
    if s == "neutral": return 3
    return 0

def encode_binary(x):
    if not isinstance(x, dict):
        return 0
    return 1 if x.get("mentioned", False) else 0

def run(file_path="deepseek_aspects_reviews.json", max_reviews=None, random_sample=False, seed=42):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if max_reviews is not None:
        if random_sample:
            random.seed(seed)
            data = random.sample(data, min(max_reviews, len(data)))
        else:
            data = data[:max_reviews]

    predictions = []
    aspect_scores = defaultdict(lambda: {"t": [], "p": []})
    y_true_all, y_pred_all = [], []
    y_true_aspect, y_pred_aspect = [], []
    exact_match_count = 0
    total = len(data)

    for review_idx, review in enumerate(data):
        text = review["review_text"]
        genre = review.get("genre")
        book_title = review.get("book_title", "N/A")

        print(f"[{review_idx+1}/{total}] {book_title} ({genre})")

        pred_base = detect_aspects_clean(
            text,
            BASE_ASPECT_LEMMAS,
            use_implicit_verbs=True,
            use_contrast=True
        )

        genre_lemmas = GENRE_ASPECT_LEMMAS.get(genre, {})
        pred_genre = detect_aspects_clean(
            text,
            genre_lemmas,
            use_implicit_verbs=False,
            use_contrast=False
        ) if genre_lemmas else {}

        pred = {**pred_base, **pred_genre}

        predictions.append({
            "id": review.get("id", review_idx),
            "book_title": book_title,
            "genre": genre,
            "base": pred_base,
            "genre_specific": pred_genre
        })

        gt = {}
        for k, v in review.get("base", {}).items():
            gt[k] = v
        for k, v in review.get("genre_specific", {}).items():
            gt[k] = v

        all_aspects = set(gt.keys()) | set(pred.keys())
        full_match = True

        for a in all_aspects:
            t = gt.get(a, {"mentioned": False, "sentiment": None})
            p = pred.get(a, {"mentioned": False, "sentiment": None})

            y_true_all.append(encode(t))
            y_pred_all.append(encode(p))
            y_true_aspect.append(encode_binary(t))
            y_pred_aspect.append(encode_binary(p))

            if t != p:
                full_match = False

            aspect_scores[a]["t"].append(encode(t))
            aspect_scores[a]["p"].append(encode(p))

        if full_match and len(all_aspects) > 0:
            exact_match_count += 1

    macro_f1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    micro_f1 = f1_score(y_true_all, y_pred_all, average="micro", zero_division=0)
    aspect_f1 = f1_score(y_true_aspect, y_pred_aspect, zero_division=0)

    detection_accuracy = accuracy_score(y_true_aspect, y_pred_aspect)

    sentiment_detection_gap = aspect_f1 - macro_f1

    print("\n" + "="*75)
    print("ГЛОБАЛЬНЫЕ МЕТРИКИ (ИДЕНТИЧНЫ LLM ZERO-SHOT)")
    print("="*75)
    print(f"Macro F1 (sentiment):      {macro_f1:.4f}")
    print(f"Micro F1 (sentiment):      {micro_f1:.4f}")
    print(f"Detection F1:              {aspect_f1:.4f}")
    print(f"Detection Accuracy:        {detection_accuracy:.4f}")
    print(f"Exact Match:               {exact_match_count}/{total} ({exact_match_count/total:.4f})")
    hamming = sum(1 for a, b in zip(y_true_all, y_pred_all) if a != b) / len(y_true_all)
    print(f"Hamming Loss:              {hamming:.4f}")
    print(f"Sentiment-Detection Gap:   {sentiment_detection_gap:.4f}")

    print("\n=== PER ASPECT METRICS ===")
    for a, v in sorted(aspect_scores.items()):
        if len(v["t"]) == 0:
            continue
        p = precision_score(v["t"], v["p"], average="macro", zero_division=0)
        r = recall_score(v["t"], v["p"], average="macro", zero_division=0)
        f = f1_score(v["t"], v["p"], average="macro", zero_division=0)
        print(f"{a:20} P: {p:.3f}  R: {r:.3f}  F1: {f:.3f}")

    with open("rule_based_predictions.json", "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print("\nРезультаты сохранены в rule_based_predictions.json")
    return predictions

if __name__ == "__main__":
    run("deepseek_aspects_reviews.json", max_reviews=300, random_sample=True, seed=42)