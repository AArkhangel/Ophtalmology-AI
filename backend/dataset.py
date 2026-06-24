import torch
from torch.utils.data import Dataset
import os
import cv2
import numpy as np
from PIL import Image

class DRIVEDataset(Dataset):
    def __init__(self, root_dir, train=True):
        possible_paths = [
            root_dir,
            '../data/DRIVE',
            '../../data/DRIVE',
            'C:/Users/Ilona/Desktop/Praktika2026/data/DRIVE',
            '/mnt/c/Users/Ilona/Desktop/Praktika2026/data/DRIVE',
        ]
        
        found_path = None
        for path in possible_paths:
            if os.path.exists(os.path.join(path, 'training')):
                found_path = path
                break
        
        if found_path is None:
            print(f"⚠️ DRIVE dataset не найден! Создаю фейковые данные.")
            self.use_fake = True
            self.fake_size = 20
            self.img_size = 512
            return
        
        self.use_fake = False
        self.root_dir = found_path
        self.train = train
        self.img_size = 512
        
        if train:
            self.images_dir = os.path.join(self.root_dir, 'training', 'images')
            self.masks_dir = os.path.join(self.root_dir, 'training', '1st_manual')
        else:
            self.images_dir = os.path.join(self.root_dir, 'test', 'images')
            self.masks_dir = os.path.join(self.root_dir, 'test', '1st_manual')
        
        self.images = []
        self.masks = []
        
        if os.path.exists(self.images_dir):
            for f in os.listdir(self.images_dir):
                if f.endswith(('.tif', '.tiff', '.png', '.jpg')):
                    self.images.append(f)
                    base_name = f.replace('_training', '_manual1').replace('.tif', '.gif').replace('.tiff', '.gif')
                    self.masks.append(base_name)
            
            self.images.sort()
            self.masks.sort()
            print(f"✅ Загружено {len(self.images)} изображений")
            print(f"✅ Загружено {len(self.masks)} масок")
        else:
            print(f"⚠️ Папка не найдена: {self.images_dir}")
            self.use_fake = True
            self.fake_size = 20
        
    def __len__(self):
        if hasattr(self, 'use_fake') and self.use_fake:
            return self.fake_size
        return len(self.images)
    
    def __getitem__(self, idx):
        if hasattr(self, 'use_fake') and self.use_fake:
            fake_img = torch.rand(3, self.img_size, self.img_size)
            fake_mask = (torch.rand(1, self.img_size, self.img_size) > 0.5).float()
            return fake_img, fake_mask
        
        # Загрузка изображения
        img_path = os.path.join(self.images_dir, self.images[idx])
        image = cv2.imread(img_path)
        if image is None:
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # ========== ОСОБАЯ ОБРАБОТКА МАСОК (учитывая, что сосуды — тонкие белые линии) ==========
        mask_path = os.path.join(self.masks_dir, self.masks[idx])
        
        # Загружаем маску
        mask = None
        if os.path.exists(mask_path):
            try:
                with Image.open(mask_path) as pil_img:
                    mask = np.array(pil_img.convert('L'))
            except:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            print(f"⚠️ Маска не загружена, создаю пустую")
            mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        
        # Применяем комплексную обработку для выделения тонких сосудов
        mask = self._extract_thin_vessels(mask)
        
        # Ресайз до нужного размера
        if image.shape[0] != self.img_size or image.shape[1] != self.img_size:
            image = cv2.resize(image, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        
        if mask.shape[0] != self.img_size or mask.shape[1] != self.img_size:
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        
        # Нормализация
        image = image.astype(np.float32) / 255.0
        mask = (mask > 128).astype(np.float32)
        
        image = torch.tensor(image).permute(2, 0, 1)
        mask = torch.tensor(mask).unsqueeze(0)
        
        return image, mask
    
    def _extract_thin_vessels(self, mask):
        """
        Специальная обработка масок с тонкими сосудами (белые линии на чёрном фоне)
        """
        if mask is None or mask.size == 0:
            return mask
        
        # 1. Повышение контраста (выделяем белые линии)
        mask = cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX)
        
        # 2. Применяем CLAHE для локального улучшения контраста
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        mask = clahe.apply(mask)
        
        # 3. Unsharp masking для выделения краёв
        blurred = cv2.GaussianBlur(mask, (3, 3), 0)
        mask = cv2.addWeighted(mask, 1.8, blurred, -0.8, 0)
        
        # 4. Морфологические операции для усиления тонких линий
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 5. Бинаризация с низким порогом (чтобы захватить тонкие сосуды)
        _, mask = cv2.threshold(mask, 25, 255, cv2.THRESH_BINARY)
        
        # 6. Морфологическое открытие для удаления шума
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # 7. Дополнительное утолщение тонких сосудов (опционально)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        return mask