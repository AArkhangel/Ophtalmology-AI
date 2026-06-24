import os
import shutil

source = "C:/Users/Ilona/Desktop/Praktika2026/data/DRIVE"
target = "C:/Users/Ilona/Desktop/Praktika2026/data/DRIVE"

os.makedirs(f"{target}/training/images", exist_ok=True)
os.makedirs(f"{target}/training/1st_manual", exist_ok=True)
os.makedirs(f"{target}/test/images", exist_ok=True)
os.makedirs(f"{target}/test/1st_manual", exist_ok=True)

print("Структура папок создана!")

if os.path.exists(source):
    print(f"Содержимое {source}:", os.listdir(source))
else:
    print(f"Папка {source} не найдена!")
    print("Укажите правильный путь к распакованному ZIP")
