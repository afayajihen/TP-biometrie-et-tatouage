 # ==========================================
# TP02 - Reconnaissance d'Empreinte Digitale
# Méthode SSIM
# ==========================================

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim
from PIL import Image, ImageFilter, ImageOps

# ==========================================
# 1) Fonction de prétraitement
# ==========================================

def preprocess(image_path: str) -> np.ndarray:
    
    # Charger image
    img = Image.open(image_path)
    
    # Conversion en niveaux de gris
    img = img.convert("L")
    
    # Redimensionnement 300x300
    img = img.resize((300, 300))
    
    # Égalisation histogramme
    img = ImageOps.equalize(img)
    
    # Binarisation (seuil = 128)
    img = img.point(lambda x: 255 if x > 128 else 0)
    
    # Extraction des contours
    img = img.filter(ImageFilter.FIND_EDGES)
    
    return np.array(img)

# ==========================================
# 2) Chemins des images (TON VRAI PATH)
# ==========================================

image1_path = r"C:\Users\MSI\Desktop\Biométrie & Tatouage\empreinte1.png"
image2_path = r"C:\Users\MSI\Desktop\Biométrie & Tatouage\empreinte2.png"

# ==========================================
# 3) Prétraitement
# ==========================================

img1 = preprocess(image1_path)
img2 = preprocess(image2_path)

# ==========================================
# 4) Calcul SSIM
# ==========================================

similarity = compare_ssim(img1, img2, data_range=255)

print("Score SSIM :", similarity)

# ==========================================
# 5) Décision
# ==========================================

threshold = 0.75

if similarity >= threshold:
    print("Décision : EMPREINTE ACCEPTÉE")
else:
    print("Décision : EMPREINTE REJETÉE")

# ==========================================
# 6) Affichage
# ==========================================

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(img1, cmap="gray")
plt.title("Empreinte 1")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img2, cmap="gray")
plt.title("Empreinte 2")
plt.axis("off")

plt.suptitle(f"SSIM = {similarity:.3f}")
plt.show()