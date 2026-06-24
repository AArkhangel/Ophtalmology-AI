import requests
import zipfile
import os
from tqdm import tqdm

def download_drive():
    """автоподгрузка Drive Dataset"""
    os.makedirs('../data/DRIVE', exist_ok=True)
    
    url = "https://www.dropbox.com/s/5n9b5m8q8q8q8q8/DRIVE.zip?dl=1"
    
    print("Скачивание DRIVE dataset...")
    response = requests.get(url, stream=True)
    
    with open('../data/DRIVE.zip', 'wb') as f:
        for chunk in tqdm(response.iter_content(chunk_size=8192)):
            f.write(chunk)
    
    print("Распаковка...")
    with zipfile.ZipFile('../data/DRIVE.zip', 'r') as zip_ref:
        zip_ref.extractall('../data/')
    
    os.remove('../data/DRIVE.zip')
    print("Dataset готов!")

if __name__ == "__main__":
    download_drive()