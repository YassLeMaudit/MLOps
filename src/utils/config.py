from pathlib import Path

# Dossiers
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
INTERIM_DIR = DATA_DIR / "interim"

#
CLASS_DIRS = {
    "1. Eczema 1677": "eczema",
    "2. Melanoma 15.75k": "melanoma",
    "4. Basal Cell Carcinoma (BCC) 3323": "bcc",
    "6. Benign Keratosis-like Lesions (BKL) 2624": "bkl",
    "3. Atopic Dermatitis - 1.25k": "ad",    
    "7. Psoriasis pictures Lichen Planus and related diseases - 2k" : "pso",
}
CLASSES = list(CLASS_DIRS.values())

# Prétraitement
IMG_SIZE = (224, 224)
SPLIT = {"train": 0.7, "val": 0.2, "test": 0.1}
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Équilibrage du TRAIN uniquement
BALANCING = {
    "strategy": "oversample",   # "none" | "oversample"
    "target": "max",            # "max" (= nb de la classe majoritaire dans TRAIN) ou un int
    "augment": True,            # appliquer des augments Albumentations sur les samples répétés
}
