#!pip uninstall -y unsloth unsloth_zoo
#!pip install -q json-repair
#!pip install --no-deps "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
#!pip install --no-deps "unsloth_zoo @ git+https://github.com/unslothai/unsloth_zoo.git"
#!pip install --no-deps xformers==0.0.28.post2 trl peft accelerate bitsandbytes tqdm
print("Unsloth installed")

# =========================
# 2. IMPORTS
# =========================
import torch
from unsloth import FastLanguageModel
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import json
from json_repair import repair_json
import re
from collections import defaultdict
import random
from tqdm import tqdm
import time
from datetime import datetime
print("Libraries loaded")


print("Loading Qwen2.5-3B-Instruct in 4-bit...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
    max_seq_length=8192,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
print("Applying torch.compile...")
model = torch.compile(model, mode="reduce-overhead")

if tokenizer.pad_token_id is None or tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
print("pad_token set")
print("Qwen2.5-3B model ready")

# =========================
# 4. DATA + ASPECTS
# =========================
try:
    with open("dataset.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    print("dataset.json loaded (utf-8)")
except UnicodeDecodeError:
    try:
        with open("dataset.json", "r", encoding="cp1251") as f:
            data = json.load(f)
        print("dataset.json loaded (cp1251)")
    except:
        with open("dataset.json", "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        print("dataset.json loaded with errors=replace")

BASE_ASPECTS = ["plot", "characters", "writing_style", "emotion", "overall_impression", "recommendation"]
GENRE_ASPECTS = {
    "Young Adult": ["pacing", "relatability"],
    "Фэнтези": ["worldbuilding", "magic_system"],
    "Детектив / Триллер": ["investigation", "tension"],
    "Романтика": ["love_story", "chemistry"],
    "Научная фантастика": ["ideas", "plausibility"],
    "Классика": ["depth", "philosophy"],
    "Нон-фикшн": ["usefulness", "insights"],
    "Ужасы / Мистика": ["atmosphere", "scare_factor"],
    "Детская литература": ["fun", "educational", "illustrations"],
    "Трагедия": ["depth", "philosophy"]
}

# =========================
# 5. ЖАНРОВЫЕ FEW-SHOT ПРИМЕРЫ (ДВА ПРИМЕРА НА ЖАНР) — ТЕ ЖЕ, ЧТО ДЛЯ 7B
# =========================
FEW_SHOT_EXAMPLES_BY_GENRE = {
    "Детектив / Триллер": [
        {
            "review_text": "Начало было скучным и затянутым. Постепенно мой интерес возрастал, и само расследование мне очень понравилось. Всё оказалось намного запутаннее и страшнее, чем я ожидала. Здесь много жестокости и порой было жутко. Героиня интересный и неоднозначный персонаж. С её появлением расследование стало ещё интереснее и динамичнее. Все члены семейства Вангер меня раздражали. Тайну пропажи я угадала почти в точности, но это не делало повествование менее интересным. Как и начало книги, финал был слишком затянут. Понравилось только само расследование. В процессе всего повествования автор уделял внимание неважным вещам и персонажам. Не жалею, что познакомилась с этой историей, но пока не хочу продолжать читать цикл дальше.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "neutral"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "neutral"},
                "overall_impression": {"mentioned": True, "sentiment": "negative"},
                "recommendation": {"mentioned": True, "sentiment": "negative"}
            },
            "genre_specific": {
                "investigation": {"mentioned": True, "sentiment": "positive"},
                "tension": {"mentioned": True, "sentiment": "positive"}
            }
        },
        {
            "review_text": "Сюжет унылый и предсказуемый. Зато персонажи прописаны отлично, очень живые и интересные. Стиль блестящий – читается легко, слог прекрасный. Эмоции только положительные, книга вызывает восторг. Впечатление замечательное, очень рекомендую. А вот расследование подкачало – скучное и нелогичное. Напряжения никакого, всё слишком плоско.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "investigation": {"mentioned": True, "sentiment": "negative"},
                "tension": {"mentioned": True, "sentiment": "negative"}
            }
        }
    ],
    "Детская литература": [
        {
            "review_text": "но что то мне не нравилось, несмотря на огромное количество положительных отзывов. Так и не решилась купить, потом и вовсе забыла про эту книгу. И вот записала сына в 3 года в библиотеку. Как только увидела на полке эту книгу, взяла не раздумывая. Пришла домой, пролистала, и разочаровалась. Текста мало, на 1.5-годовалого, рисунки я такие не люблю. В общем решила, что мы из нее выросли уже. Я ошибалась. Сыну книга понравилась. Мы прочитали ее подряд 3 раза, что уже очень давно не случалось. И прочитали бы ещё, но я предложила почитать другую книгу, так же взятую в библиотеке. Понравилась не из за текста, из него сын вырос, а понравилось вставлять пальчик в каждую дырочку и перечислять, что же ещё такого съела голодная гусеница. Цена на мой взгляд завышена, даже с максимальной скидкой. Многие пишут, что книгу можно использовать для изучения дней недели, ну с этой целью можно и подешевле что то купить.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": False, "sentiment": None},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "mixed"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": False, "sentiment": None}
            },
            "genre_specific": {
                "fun": {"mentioned": True, "sentiment": "positive"},
                "educational": {"mentioned": True, "sentiment": "neutral"},
                "illustrations": {"mentioned": True, "sentiment": "negative"}
            }
        },
        {
            "review_text": "Сюжет скучный и неинтересный. Текст написан прекрасно – легко, увлекательно. Эмоции только негативные, книга вызвала раздражение. Впечатление плохое. Веселья ноль, не смешно. Зато книга очень познавательная, многому учит. Иллюстрации великолепные, настоящие шедевры.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": False, "sentiment": None},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "negative"},
                "overall_impression": {"mentioned": True, "sentiment": "negative"},
                "recommendation": {"mentioned": False, "sentiment": None}
            },
            "genre_specific": {
                "fun": {"mentioned": True, "sentiment": "negative"},
                "educational": {"mentioned": True, "sentiment": "positive"},
                "illustrations": {"mentioned": True, "sentiment": "positive"}
            }
        }
    ],
    "Классика": [
        {
            "review_text": "Пожалуй, одно из самых сложных произведений в мировой литературе. Оно вызывает уважение и восхищение, но в то же время может быть непреодолимым испытанием для многих читателей. Не каждый решится на это непростое путешествие, и не каждый сможет дойти до конца. Книга состоит из 18 глав, каждая из которых может быть воспринята как отдельное произведение.  Мне книга далась с большим трудом. Порой я не могла увидеть историю, а чувствовала, что просто читаю сплошной, на первый взгляд, бесмысленный текст. Люди, которые перечитывают, настоящие герои. Она требует огромного количества времени, усилий и сосредоточенности. Это не просто чтение, это погружение в сложный мир, где каждое слово, каждая фраза может иметь свой особый смысл.  Произведение вызывает смешанные чувства. С одной стороны, это гениальное творение, которое отражает множество аспектов человеческой жизни. С другой стороны, это непросто для восприятия и может быть утомительным. Я ни в коем случае не буду советовать или не советовать читать это произведение. Я считаю, что каждый человек должен сам решить, готов ли он к такому испытанию.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "mixed"},
                "overall_impression": {"mentioned": True, "sentiment": "neutral"},
                "recommendation": {"mentioned": True, "sentiment": "neutral"}
            },
            "genre_specific": {
                "depth": {"mentioned": True, "sentiment": "positive"},
                "philosophy": {"mentioned": True, "sentiment": "positive"}
            }
        },
        {
            "review_text": "Сюжет скучный и затянутый, герои плоские и невыразительные. Зато язык великолепен, стиль блистательный. Эмоции отрицательные, книга навевает тоску. Общее впечатление отличное – классика, которую стоит прочесть. Рекомендую всем. Глубины нет, философия примитивна.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": True, "sentiment": "negative"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "negative"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "depth": {"mentioned": True, "sentiment": "negative"},
                "philosophy": {"mentioned": True, "sentiment": "negative"}
            }
        }
    ],
    "Научная фантастика": [
        {
            "review_text": "Задумка - гениальная. Представте себя на месте человека оказавшегося на огромной планете с минимальным набором для выживания. За самого персонажа автору можно простить все остальные минусы его произведения. А их не мало. Первый и главный минус, это язык повествования. Сухой, наполненный непонятными терминами и аббревиатурами. Мне было очень сложно читать. Может стоило забить на научное подоплеку всего и читать текст именно как художественное произведение, но язык повествования очень сух и сложен для восприятия. Если вы любите объемные красочные описания, эта книга не для вас. В тех частях, которые ведутся от имени Уотни, все понятно, т.к. они сделаны в формате дневника героя. Но кто мешал автору развернуться в других главах? По сюжету книги все ясно и предсказуемо. Но основная мысль не в том, что Марк Уотни выживет, а в том - как он это сделает. В этом и есть \"изюминка\" книги. Читать вам \"Марсианина\" или нет, решать только вам. Лично я навряд ли возьмусь за нее снова, но свое удовольствие от процесса чтения я получила. Непосредственно по самому изданию: книжка выдержала 2 неделе в женской сумке и почти не истрепалась. А это о многом говорит.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "neutral"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "negative"}
            },
            "genre_specific": {
                "ideas": {"mentioned": True, "sentiment": "positive"},
                "plausibility": {"mentioned": True, "sentiment": "negative"}
            }
        },
        {
            "review_text": "Сюжет захватывающий и оригинальный. Персонажи плоские и неинтересные. Стиль прекрасный, читается на одном дыхании. Эмоции негативные – книга разочаровала. Впечатление плохое, не понравилось. Рекомендую любителям жанра, стоит прочитать. Идея слабая, неоригинальная. Зато правдоподобность высокая, всё логично.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "negative"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "negative"},
                "overall_impression": {"mentioned": True, "sentiment": "negative"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "ideas": {"mentioned": True, "sentiment": "negative"},
                "plausibility": {"mentioned": True, "sentiment": "positive"}
            }
        }
    ],
    "Ужасы / Мистика": [
        {
            "review_text": "Общее впечатление от книги. Разрозненные. Местами было даже очень увлекательно. Бесконечные прыжки во времени то из 1958 года в 1985-й и обратно, то воспоминания внутри воспоминаний. В какой-то момент я даже была дезориентирована. Культовый образ клоуна Пеннивайза, растиражированный издательствами и киноиндустрией, на поверку оказывается лишь фрагментом романа. Вместо этого большую часть времени читатели наблюдают за детской «Улицей Сезам»: кто кого обидел, кто в кого влюбился, кто с кем подрался. Я всю книгу ждала того самого захватывающего и леденящего кровь. Правда в одном моменте таки дождалась ощущения \"от чтения не оторваться\", но потом все закончилось. К финалу книги, я уже хотела быстрее распрощаться со всеми героями и их страхами. Кажется сам автор тоже испытывал усталость и эпическая битва со Злом для меня вышла какой-то слишком пафосной. Читать или нет? И да, и нет. Не уверена, что можно многое потерять если не открывать этот культовый роман.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "neutral"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "negative"},
                "overall_impression": {"mentioned": True, "sentiment": "neutral"},
                "recommendation": {"mentioned": True, "sentiment": "neutral"}
            },
            "genre_specific": {
                "atmosphere": {"mentioned": True, "sentiment": "positive"},
                "scare_factor": {"mentioned": True, "sentiment": "positive"}
            }
        },
        {
            "review_text": "Сюжет скучный, не страшный. Персонажи прописаны отлично, глубокие и запоминающиеся. Стиль блестящий, очень атмосферный. Эмоции только положительные, книга вызывает интерес. Впечатление замечательное, рекомендую всем. Атмосфера подкачала – совсем не жутко. Страшного ничего нет, скукотища.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "atmosphere": {"mentioned": True, "sentiment": "negative"},
                "scare_factor": {"mentioned": True, "sentiment": "negative"}
            }
        }
    ],
    "Нон-фикшн": [
        {
            "review_text": "Одна из моих самых любимых тем. Патологоанатомы - детективы в белых халатах. Книга небольшая, читается быстро, не сильно перегружена научными терминами, человеку, связанному с медициной, даётся просто. При этом в книге не так много интересных фактов и случаев из врачебной практики, ради которых я и брался ее читать. Не дотягивает до того чтобы рекомендовать, но о прочтении не жалею",
            "base": {
                "plot": {"mentioned": False, "sentiment": None},
                "characters": {"mentioned": False, "sentiment": None},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "neutral"},
                "overall_impression": {"mentioned": True, "sentiment": "neutral"},
                "recommendation": {"mentioned": True, "sentiment": "negative"}
            },
            "genre_specific": {
                "usefulness": {"mentioned": True, "sentiment": "neutral"},
                "insights": {"mentioned": True, "sentiment": "neutral"}
            }
        },
        {
            "review_text": "Стиль написания ужасный, читать невозможно. Эмоции положительные – книга вдохновляет. Впечатление отличное, очень понравилось. Рекомендую всем. Очень полезная книга, масса ценных инсайтов.",
            "base": {
                "plot": {"mentioned": False, "sentiment": None},
                "characters": {"mentioned": False, "sentiment": None},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "usefulness": {"mentioned": True, "sentiment": "positive"},
                "insights": {"mentioned": True, "sentiment": "positive"}
            }
        }
    ],
    "Романтика": [
        {
            "review_text": "Отличная книга. Роман оставляет очень приятное впечатление, он умный, ироничный и при этом душевный. Хотя читать её иногда нужно с настроем из-за языка, непривычного для нашего времени. Но именно благодаря такому слогу удается хорошо передать атмосферу той эпохи. Сюжет примерно всем знаком, поэтому догадываешься, чем всё закончится, но главное – как герои к этому придут. Интересно наблюдать, как герои делают выводы, ошибаются и взрослеют. Хоть слог довольно замысловатый за ним трудно разглядеть героев. Все их действия и слова кажутся карикатурными и наигранными. Элизабет кажется не умной и острой на язык, а упрямой и предвзятой. Мистер Дарси не кажется загадочным, а просто холодным и черствым (хотя его благородство в финале впечатляет). Во все же, «Гордость и предубеждение» – это роман, который стоит прочитать хотя бы раз в жизни.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "mixed"},
                "writing_style": {"mentioned": True, "sentiment": "neutral"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "love_story": {"mentioned": True, "sentiment": "positive"},
                "chemistry": {"mentioned": True, "sentiment": "neutral"}
            }
        },
        {
            "review_text": "Сюжет предсказуемый и скучный. Персонажи неприятные, отталкивающие. Стиль великолепен, язык красивый. Эмоции негативные – разочарование. Впечатление плохое, не рекомендую. Любовная линия неубедительная. Зато химия между героями искрит, очень естественно.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": True, "sentiment": "negative"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "negative"},
                "overall_impression": {"mentioned": True, "sentiment": "negative"},
                "recommendation": {"mentioned": True, "sentiment": "negative"}
            },
            "genre_specific": {
                "love_story": {"mentioned": True, "sentiment": "negative"},
                "chemistry": {"mentioned": True, "sentiment": "positive"}
            }
        }
    ],
    "Трагедия": [
        {
            "review_text": "По сюжету условия сделки крайне просты, за 1 прожитый дополнительно день, почтальону придётся отказаться от 1 вещи, бесследно для него и всего мира, при отказе — герой умирает. Но не все так просто, когда имеешь дело с самим дьяволом. Во всей этой фантастичной ситуации, автор оставил огромную дыру. Каждый день, что прожил наш герой, исчезали вещи, что были напрямую связаны с его близкими людьми, их работой и в целом жизни. Мы ведь понимаем, что если что-то бесследно исчезает, то люди, которые были напрямую от этого зависимы, должны были тоже исчезнуть, ну или хотя бы их история должна была быть переписана. Хоть это и фантастика, но она крайне нелогично построена, автор допускает слишком много брешей, тем самым вгоняя читателя в тупик. Конечно я могу многое додумать, нарисовать свое представление и остаться с этими мыслями до самого конца, но черт, это реально немного раздражает, как и количество клише. Вся эта невероятная история навела меня лишь на 1, пожалуй самую главную, мысль. А на что ты готов пойти, чтобы получить 1 дополнительный день жизни, от чего откажешься? Сможешь ли ты прожить без музыки и фильмов, без котов и часов ...? Пожалуй, многие бы ответили — да. Наш ответ будет касаться только нас и мы вероятно не задумаемся о том, как это скажется на других.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "neutral"},
                "characters": {"mentioned": True, "sentiment": "neutral"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "neutral"},
                "overall_impression": {"mentioned": True, "sentiment": "neutral"},
                "recommendation": {"mentioned": False, "sentiment": None}
            },
            "genre_specific": {
                "depth": {"mentioned": True, "sentiment": "positive"},
                "philosophy": {"mentioned": True, "sentiment": "positive"}
            }
        },
        {
            "review_text": "Сюжет захватывающий, держит в напряжении. Персонажи глубокие, вызывают сопереживание. Стиль блестящий, читается легко. Эмоции сильные, книга тронула до глубины души. Впечатление отличное. Глубины нет, философия примитивна.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": False, "sentiment": None}
            },
            "genre_specific": {
                "depth": {"mentioned": True, "sentiment": "negative"},
                "philosophy": {"mentioned": True, "sentiment": "negative"}
            }
        }
    ],
    "Фэнтези": [
        {
            "review_text": "Когда уже кажется, что вот она, развязка, курс сюжета кардинально меняется. Сюжету плюсик за неординарное, но логичное развитие. Персонажи Хелена, от лица которой идёт повествование, прописана слабо. Читаешь и чувствуешь, что писал мужчина, а не женщина. Её эмоции, мысли и переживания не ощущаются полноценными. Если другие, мужские персонажи раскрыты неплохо, то с главной героиней автору не удалось сработаться. И это в вселенной а-ля средневековье. Другой же женский персонаж - правосудие Августа - предстаёт \"немного не в себе\", хотя её-то мотивация и поведение более чем понятны и логичны. Вселенная книги понятна, местами даже забываешь, что в ней присутствует какая-то магия. Определённо понравился сеанс некромантии, от которого даже небольшие мурашки по коже побежали. В целом создается ощущение холодных ветров, грязной слякоти под ногами, да мокрых каменных стен, как и должно быть в таком произведении. Послевкусие У автора есть одна привычка, которая вот прям коробит меня, как читателя. Не знаю, как этого не заметили редакторы, которые готовили книгу к публикации, но это действительно очень сильно бросается в глаза. Один раз на страниц сто - хорошо, но не сто раз на десять страниц. Я утрирую, но не сильно. История явно не закончена, что автор и не скрывает. Вторую часть читать буду, но с надеждой, что автор возьмёт себя в руки и исправит эту манеру в лучшую сторону.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "negative"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "neutral"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "neutral"}
            },
            "genre_specific": {
                "worldbuilding": {"mentioned": True, "sentiment": "positive"},
                "magic_system": {"mentioned": True, "sentiment": "positive"}
            }
        },
        {
            "review_text": "Сюжет скучный, неинтересный. Персонажи живые, харизматичные. Стиль прекрасный, язык красивый. Эмоции положительные, книга вызывает восторг. Впечатление негативное, не зашло. Рекомендую любителям жанра. Мир книги плоский, не проработанный. Магическая система слабая, нелогичная.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "negative"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "worldbuilding": {"mentioned": True, "sentiment": "negative"},
                "magic_system": {"mentioned": True, "sentiment": "negative"}
            }
        }
    ],
    "Young Adult": [
        {
            "review_text": "На днях закончила читать книгу, но не могла сформулировать мысли. Мне очень полюбилась книга другая книга и по этой причине от новой книги я ждала схожих ощущений, но они были иными) Книга в целом интересная, история действительно тайная, запутанная (на 700 страниц растянутая), вся пронизанная интересом к древнегреческому языку, культуре Древней Греции, а также тайным сборищам небольшой группы студентов и даже интересом к вакханалиям.. Поскольку древнегреческий я как-то не очень люблю, а склонность к мистическим оргиям и последующему убийству невинного человека мне не приемлема, пусть даже это единственный выход из ситуации, то дочитала я книгу с трудом. НО, Донна Тартт в любом случае, великолепный рассказчик, меня просто удивляет ее способность по какой-либо выбранной теме так глубоко вникать во всю суть, будь это любовь к антиквариату или в греческому. Поэтому автор молодец) История интересная, заставляет подумать о многом, но я не согла решить для себя - можно ли оправдать убийцу и простить виновных.. Книга пополнит место в моей коллекции.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "positive"},
                "characters": {"mentioned": True, "sentiment": "negative"},
                "writing_style": {"mentioned": True, "sentiment": "positive"},
                "emotion": {"mentioned": True, "sentiment": "neutral"},
                "overall_impression": {"mentioned": True, "sentiment": "positive"},
                "recommendation": {"mentioned": True, "sentiment": "positive"}
            },
            "genre_specific": {
                "pacing": {"mentioned": True, "sentiment": "negative"},
                "relatability": {"mentioned": True, "sentiment": "neutral"}
            }
        },
        {
            "review_text": "Сюжет предсказуемый и затянутый. Персонажи великолепные, близкие читателю. Стиль ужасный, читать тяжело. Эмоции положительные, книга вызывает отклик. Впечатление негативное, разочарование. Не рекомендую. Темп повествования отличный, динамично. Герои очень relatable, вызывают симпатию.",
            "base": {
                "plot": {"mentioned": True, "sentiment": "negative"},
                "characters": {"mentioned": True, "sentiment": "positive"},
                "writing_style": {"mentioned": True, "sentiment": "negative"},
                "emotion": {"mentioned": True, "sentiment": "positive"},
                "overall_impression": {"mentioned": True, "sentiment": "negative"},
                "recommendation": {"mentioned": True, "sentiment": "negative"}
            },
            "genre_specific": {
                "pacing": {"mentioned": True, "sentiment": "positive"},
                "relatability": {"mentioned": True, "sentiment": "positive"}
            }
        }
    ]
}

# =========================
# 6. ПАРСЕР И ПРОМПТ (С ДВУМЯ ПРИМЕРАМИ)
# =========================
def improved_parse_json(text):
    if not isinstance(text, str):
        return {}
    text = text.strip()

    if "Ты — высококвалифицированный эксперт" in text or "ПРАВИЛА (обязательно соблюдать)" in text:
        json_pos = text.rfind("JSON:")
        if json_pos != -1:
            text = text[json_pos + 5:].strip()
        else:
            json_pos = text.rfind("{")
            if json_pos != -1:
                text = text[json_pos:]

    text = re.sub(r'```json\s*|\s*```', '', text)

    try:
        fixed = repair_json(text)
        parsed = json.loads(fixed)
        if isinstance(parsed, dict):
            return parsed
        elif isinstance(parsed, list) and parsed:
            return max((item for item in parsed if isinstance(item, dict)), key=lambda x: len(x), default={})
    except:
        pass

    candidates = re.findall(r'\{[\s\S]*?\}', text)
    if not candidates:
        candidates = re.findall(r'\{.*\}', text, re.DOTALL)

    best = {}
    max_keys = -1
    for cand in candidates[-6:]:
        try:
            fixed = repair_json(cand)
            p = json.loads(fixed)
            if isinstance(p, dict) and len(p) > max_keys:
                best = p
                max_keys = len(p)
        except:
            continue
    return best

def build_few_shot_prompt(text, genre):
    genre_aspects = GENRE_ASPECTS.get(genre, [])
    all_aspects = BASE_ASPECTS + genre_aspects
    aspect_list = ", ".join(all_aspects)

    examples = FEW_SHOT_EXAMPLES_BY_GENRE.get(genre, FEW_SHOT_EXAMPLES_BY_GENRE["Детектив / Триллер"])
    examples_str = ""
    for idx, ex in enumerate(examples, 1):
        ex_json = {**ex["base"], **ex.get("genre_specific", {})}
        cleaned = {}
        for k, v in ex_json.items():
            if isinstance(v, dict):
                cleaned[k] = {"mentioned": v.get("mentioned", False), "sentiment": v.get("sentiment", None)}
            else:
                cleaned[k] = v
        ex_json_str = json.dumps(cleaned, ensure_ascii=False)
        examples_str += f"\nПример {idx} для жанра {genre}:\nОтзыв: {ex['review_text']}\nЖанр: {genre}\nРазрешённые аспекты: {aspect_list}\nJSON: {ex_json_str}\n"

    prompt = f"""Ты — высококвалифицированный эксперт по анализу книжных отзывов.
Выполни точный многоаспектный анализ тональности.

Вот примеры правильного анализа для жанра {genre}:
{examples_str}
Теперь проанализируй следующий отзыв.

Отзыв:
{text}
Жанр: {genre}
Разрешённые аспекты: {aspect_list}
ПРАВИЛА (обязательно соблюдать):
- Используй ТОЛЬКО аспекты из списка выше. НЕ ДОБАВЛЯЙ никакие другие.
- "mentioned": true — только если аспект явно или косвенно упомянут.
- "mentioned": false — если аспект не упомянут.
- "sentiment" указывай только если "mentioned": true.
- Допустимые значения sentiment: "positive", "negative", "neutral", "mixed".
- Ответ должен быть ИСКЛЮЧИТЕЛЬНО валидным JSON-объектом.
- Без объяснений, без ```json, без приветствий.

JSON:"""
    return prompt

# =========================
# 7. ВАЛИДАЦИЯ
# =========================
def validate_prediction(pred, allowed_aspects):
    validated = {}
    valid_sentiments = ["positive", "negative", "neutral", "mixed"]

    for aspect in allowed_aspects:
        if aspect in pred and isinstance(pred[aspect], dict):
            val = pred[aspect]
            mentioned = bool(val.get("mentioned", False))
            sentiment = val.get("sentiment")
            if mentioned and sentiment not in valid_sentiments + [None]:
                print(f"WARNING: Aspect '{aspect}': invalid sentiment '{sentiment}'")
                sentiment = None
            validated[aspect] = {
                "mentioned": mentioned,
                "sentiment": sentiment if sentiment in valid_sentiments else None
            }
        else:
            validated[aspect] = {"mentioned": False, "sentiment": None}
    return validated

# =========================
# 8. ENCODING
# =========================
def encode_sentiment(x):
    if not isinstance(x, dict) or not x.get("mentioned", False):
        return 0
    s = x.get("sentiment")
    if s == "positive": return 1
    if s == "negative": return 2
    if s == "neutral": return 3
    if s == "mixed": return 4
    return 0

def encode_detection(x):
    if not isinstance(x, dict):
        return 0
    return 1 if x.get("mentioned", False) else 0

# =========================
# 9. ВЫБОРКА (300 отзывов, как в zero-shot)
# =========================
random.seed(42)
genre_groups = defaultdict(list)
for sample in data:
    genre_groups[sample["genre"]].append(sample)

selected_samples = []
for genre, group in genre_groups.items():
    k = min(30, len(group))
    selected_samples.extend(random.sample(group, k))

random.shuffle(selected_samples)
selected_samples = selected_samples[:300]
print(f"\nSelected {len(selected_samples)} samples (stratified by genre)")

genre_counts = defaultdict(int)
for sample in selected_samples:
    genre_counts[sample["genre"]] += 1
print("\nGenre distribution:")
for genre, count in sorted(genre_counts.items()):
    print(f"  {genre}: {count} reviews")

# =========================
# 10. BATCH INFERENCE (С ДВУМЯ ПРИМЕРАМИ)
# =========================
batch_size = 4
MAX_REVIEW_TOKENS = 2800
MAX_INPUT_LENGTH = 6000
results = []
print(f"\nRunning few-shot batch inference with two examples per genre (batch_size={batch_size})...")

def generate_batch(prompts):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_LENGTH).to("cuda")
    input_lengths = inputs.attention_mask.sum(dim=1).tolist()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            repetition_penalty=1.08,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return outputs, input_lengths

start_time = time.time()

for i in tqdm(range(0, len(selected_samples), batch_size), desc="Processing batches"):
    batch = selected_samples[i:i + batch_size]
    prompts = []
    for sample in batch:
        review_text = sample["review_text"]
        encoded = tokenizer.encode(review_text, add_special_tokens=False)
        if len(encoded) > MAX_REVIEW_TOKENS:
            encoded = encoded[:MAX_REVIEW_TOKENS]
            review_text = tokenizer.decode(encoded, skip_special_tokens=True) + "\n... [review truncated]"
        prompts.append(build_few_shot_prompt(review_text, sample["genre"]))

    outputs, input_lengths = generate_batch(prompts)

    for j, sample in enumerate(batch):
        generated_tokens = outputs[j][input_lengths[j]:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        parsed = improved_parse_json(response)

        allowed_aspects = BASE_ASPECTS + GENRE_ASPECTS.get(sample["genre"], [])
        validated_pred = validate_prediction(parsed, allowed_aspects)

        results.append({
            "id": sample["id"],
            "genre": sample["genre"],
            "true": sample,
            "pred": validated_pred,
        })

inference_time = time.time() - start_time
print(f"\nProcessing completed. Processed {len(results)} reviews.")
print(f"Generation time: {inference_time:.2f} seconds ({inference_time/60:.2f} minutes)")

# =========================
# 11. МЕТРИКИ (те же, что в zero-shot)
# =========================
y_true_sentiment, y_pred_sentiment = [], []
y_true_detection, y_pred_detection = [], []
aspect_scores_sentiment = defaultdict(lambda: {"t": [], "p": []})
aspect_scores_detection = defaultdict(lambda: {"t": [], "p": []})
exact_match = 0
total = len(results)

for r in results:
    true = r["true"]
    pred_raw = r.get("pred", {}) if isinstance(r.get("pred"), dict) else {}
    genre = r["genre"]

    allowed = set(BASE_ASPECTS + GENRE_ASPECTS.get(genre, []))

    gt = {}
    for k, v in true.get("base", {}).items():
        if k in allowed: gt[k] = v
    for k, v in true.get("genre_specific", {}).items():
        if k in allowed: gt[k] = v

    pred = {k: v for k, v in pred_raw.items() if k in allowed}

    all_aspects = set(gt.keys()) | set(pred.keys())
    full_match = True

    for a in all_aspects:
        t = gt.get(a, {"mentioned": False, "sentiment": None})
        p = pred.get(a, {"mentioned": False, "sentiment": None})

        y_true_sentiment.append(encode_sentiment(t))
        y_pred_sentiment.append(encode_sentiment(p))
        aspect_scores_sentiment[a]["t"].append(encode_sentiment(t))
        aspect_scores_sentiment[a]["p"].append(encode_sentiment(p))

        y_true_detection.append(encode_detection(t))
        y_pred_detection.append(encode_detection(p))
        aspect_scores_detection[a]["t"].append(encode_detection(t))
        aspect_scores_detection[a]["p"].append(encode_detection(p))

        if t != p:
            full_match = False

    if full_match and len(all_aspects) > 0:
        exact_match += 1

macro_f1_sentiment = f1_score(y_true_sentiment, y_pred_sentiment, average="macro", zero_division=0)
micro_f1_sentiment = f1_score(y_true_sentiment, y_pred_sentiment, average="micro", zero_division=0)
detection_f1 = f1_score(y_true_detection, y_pred_detection, zero_division=0)
detection_accuracy = accuracy_score(y_true_detection, y_pred_detection)
hamming_loss = sum(1 for a, b in zip(y_true_sentiment, y_pred_sentiment) if a != b) / len(y_true_sentiment)

print("\n" + "="*80)
print("FEW-SHOT RESULTS (2 EXAMPLES PER GENRE) — QWEN2.5-3B")
print("="*80)
print(f"Macro F1 (sentiment):      {macro_f1_sentiment:.4f}")
print(f"Micro F1 (sentiment):      {micro_f1_sentiment:.4f}")
print(f"Detection F1:              {detection_f1:.4f}")
print(f"Detection Accuracy:        {detection_accuracy:.4f}")
print(f"Exact Match:               {exact_match}/{total} ({exact_match/total:.4f})")
print(f"Hamming Loss:              {hamming_loss:.4f}")
print(f"Sentiment-Detection Gap:   {detection_f1 - macro_f1_sentiment:.4f}")

print("\n" + "="*80)
print("PER-ASPECT SENTIMENT METRICS (mention + sentiment)")
print("="*80)
print(f"{'Aspect':<20} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<8}")
print("-"*80)

for a in sorted(aspect_scores_sentiment.keys()):
    scores = aspect_scores_sentiment[a]
    if len(scores["t"]) == 0:
        continue
    p = precision_score(scores["t"], scores["p"], average="macro", zero_division=0)
    r = recall_score(scores["t"], scores["p"], average="macro", zero_division=0)
    f = f1_score(scores["t"], scores["p"], average="macro", zero_division=0)
    support = len(scores["t"])
    print(f"{a:<20} {p:<10.3f} {r:<10.3f} {f:<10.3f} {support:<8}")

print("\n" + "="*80)
print("PER-ASPECT DETECTION METRICS (only mention)")
print("="*80)
print(f"{'Aspect':<20} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<8}")
print("-"*80)

for a in sorted(aspect_scores_detection.keys()):
    scores = aspect_scores_detection[a]
    if len(scores["t"]) == 0:
        continue
    p = precision_score(scores["t"], scores["p"], zero_division=0)
    r = recall_score(scores["t"], scores["p"], zero_division=0)
    f = f1_score(scores["t"], scores["p"], zero_division=0)
    support = len(scores["t"])
    print(f"{a:<20} {p:<10.3f} {r:<10.3f} {f:<10.3f} {support:<8}")

print("\n" + "="*80)
print("GAP ANALYSIS (Detection F1 - Sentiment F1)")
print("="*80)
print(f"{'Aspect':<20} {'Detect F1':<12} {'Sent F1':<12} {'Gap':<10} {'Interpretation':<30}")
print("-"*80)

for a in sorted(aspect_scores_detection.keys()):
    if a not in aspect_scores_sentiment:
        continue
    det_scores = aspect_scores_detection[a]
    sent_scores = aspect_scores_sentiment[a]
    if len(det_scores["t"]) == 0:
        continue
    det_f1 = f1_score(det_scores["t"], det_scores["p"], zero_division=0)
    sent_f1 = f1_score(sent_scores["t"], sent_scores["p"], average="macro", zero_division=0)
    gap = det_f1 - sent_f1
    if gap > 0.3:
        interp = "FINDS BUT SENTIMENT WRONG"
    elif gap > 0.1:
        interp = "FINDS, often wrong sentiment"
    elif gap > 0:
        interp = "FINDS, good sentiment"
    else:
        interp = "PROBLEMS with detection"
    print(f"{a:<20} {det_f1:<12.3f} {sent_f1:<12.3f} {gap:<10.3f} {interp:<30}")

print("\n" + "="*80)
print("DIAGNOSTICS")
print("="*80)

avg_pred_aspects = sum(len([a for a in r["pred"] if r["pred"][a]["mentioned"]]) for r in results) / len(results)
gt_aspects_count = []
for r in results:
    true = r["true"]
    count = 0
    for v in true.get("base", {}).values():
        if v.get("mentioned", False):
            count += 1
    for v in true.get("genre_specific", {}).values():
        if v.get("mentioned", False):
            count += 1
    gt_aspects_count.append(count)
avg_true_aspects = sum(gt_aspects_count) / len(results)

print(f"Average mentioned aspects:")
print(f"   Ground Truth: {avg_true_aspects:.1f}")
print(f"   Predictions: {avg_pred_aspects:.1f}")
print(f"   Difference: {avg_pred_aspects - avg_true_aspects:.1f}")

valid_responses = sum(1 for r in results if len(r["pred"]) > 0)
print(f"\nJSON parsing quality: {valid_responses}/{total} ({valid_responses/total:.1%})")

total_predictions = len(y_true_detection)
correct_detections = sum(1 for t, p in zip(y_true_detection, y_pred_detection) if t == 1 and p == 1)
false_positives = sum(1 for t, p in zip(y_true_detection, y_pred_detection) if t == 0 and p == 1)
false_negatives = sum(1 for t, p in zip(y_true_detection, y_pred_detection) if t == 1 and p == 0)

print(f"\nDetection statistics (over all aspects):")
print(f"   Total predictions: {total_predictions}")
print(f"   Correct detections: {correct_detections} ({correct_detections/total_predictions*100:.1f}%)")
print(f"   False positives: {false_positives} ({false_positives/total_predictions*100:.1f}%)")
print(f"   False negatives: {false_negatives} ({false_negatives/total_predictions*100:.1f}%)")

# =========================
# 12. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# =========================
output_file = f"few_shot_qwen2.5_3b_two_examples_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
final_data = {
    "metadata": {
        "model": "Qwen2.5-3B-Instruct 4-bit",
        "mode": "few-shot (2 examples per genre, max_input_length=6000)",
        "samples": len(results),
        "batch_size": batch_size,
        "max_seq_length": 8192,
        "max_new_tokens": 400,
        "max_review_tokens": MAX_REVIEW_TOKENS,
        "inference_time_seconds": round(inference_time, 2),
        "inference_time_minutes": round(inference_time / 60, 2),
        "generation_config": {
            "temperature": 0.0,
            "top_p": 1.0,
            "do_sample": False,
            "repetition_penalty": 1.08
        }
    },
    "metrics": {
        "macro_f1_sentiment": macro_f1_sentiment,
        "micro_f1_sentiment": micro_f1_sentiment,
        "detection_f1": detection_f1,
        "detection_accuracy": detection_accuracy,
        "exact_match_rate": exact_match/total,
        "hamming_loss": hamming_loss,
        "sentiment_detection_gap": detection_f1 - macro_f1_sentiment
    },
    "diagnostics": {
        "avg_true_aspects": avg_true_aspects,
        "avg_pred_aspects": avg_pred_aspects,
        "json_parse_rate": valid_responses/total,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    },
    "results": results
}

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(final_data, f, ensure_ascii=False, indent=2)

print(f"\nResults saved to: {output_file}")
print("\nExperiment completed.")