input_file = "rusentilex_2017.txt"
output_file = "rusentilex_polarity.tsv"

with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

with open(output_file, "w", encoding="utf-8") as out:
    out.write("token\tpolarity\n")
    
    count = 0
    for line in lines:
        line = line.strip()
        if not line or line.startswith("!") or line.startswith("#"):
            continue
        
        parts = [p.strip() for p in line.split(", ")]
        
        if len(parts) < 5:
            continue
      
        lemma = parts[2].lower()
        sentiment_str = parts[3].lower()
        
        if sentiment_str == "positive":
            polarity = 1
        elif sentiment_str == "negative":
            polarity = -1
        else:
            polarity = 0  
        
        out.write(f"{lemma}\t{polarity}\n")
        count += 1

print(f"Готово! Обработано {count} записей.")
print(f"Файл сохранён как: {output_file}")
print("Размер файла должен быть несколько мегабайт.")