import os
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import matplotlib.pyplot as plt

# ==========================================================
# CREATION DOSSIER RESULTS
# ==========================================================
if not os.path.exists("results"):
    os.makedirs("results")

# ==========================================================
# PARTIE 1 — Lecture et affichage image originale
# ==========================================================
image_path = r"C:\Users\MSI\Desktop\Biométrie & Tatouage\images.jpeg"
img = Image.open(image_path)


plt.figure("Image originale")
plt.subplot(1, 1, 1)
plt.imshow(img)
plt.axis("off")
plt.title("Image Originale")
plt.show()

img.save("results/image_originale.png")

# ==========================================================
# PARTIE 2 — Redimensionnement
# ==========================================================
img_resized = img.resize((300, 150))

plt.figure("Redimensionnement")
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_resized)
plt.title("Redimensionnée")
plt.axis("off")

plt.show()
img_resized.save("results/image_redimensionnee.png")

# ==========================================================
# PARTIE 3 — Luminosité
# ==========================================================
enhancer = ImageEnhance.Brightness(img)
img_bright = enhancer.enhance(1.5)

plt.figure("Luminosité")
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_bright)
plt.title("Luminosité augmentée")
plt.axis("off")

plt.show()
img_bright.save("results/image_luminosite_augmente.png")

# ==========================================================
# PARTIE 4 — Niveaux de gris
# ==========================================================
img_gray = img.convert("L")

plt.figure("Niveaux de gris")
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_gray, cmap="gray")
plt.title("Gris")
plt.axis("off")

plt.show()
img_gray.save("results/image_gris.png")

# ==========================================================
# PARTIE 5 — Binarisation
# ==========================================================
seuil = 128
img_binary = img_gray.point(lambda p: 255 if p > seuil else 0)

plt.figure("Binarisation")
plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap="gray")
plt.title("Gris")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_binary, cmap="gray")
plt.title("Binaire")
plt.axis("off")

plt.show()
img_binary.save("results/image_binarisee.png")

# ==========================================================
# PARTIE 6 — Détection des contours
# ==========================================================
img_edges = img_gray.filter(ImageFilter.FIND_EDGES)

plt.figure("Contours")
plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap="gray")
plt.title("Gris")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_edges, cmap="gray")
plt.title("Contours")
plt.axis("off")

plt.show()
img_edges.save("results/image_contours.png")

# ==========================================================
# PARTIE 7 — Flou Gaussien
# ==========================================================
img_blur1 = img.filter(ImageFilter.GaussianBlur(radius=1))
img_blur2 = img.filter(ImageFilter.GaussianBlur(radius=2))
img_blur3 = img.filter(ImageFilter.GaussianBlur(radius=3))

plt.figure("Flou Gaussien")
plt.subplot(1, 3, 1)
plt.imshow(img_blur1)
plt.title("Radius=1")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(img_blur2)
plt.title("Radius=2")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(img_blur3)
plt.title("Radius=3")
plt.axis("off")

plt.show()

img_blur3.save("results/image_flou_gaussien.png")

# ==========================================================
# PARTIE 8 — Histogramme
# ==========================================================
hist = img_gray.histogram()

plt.figure("Histogramme")
plt.plot(hist)
plt.title("Histogramme Image Grise")
plt.xlabel("Niveau de gris")
plt.ylabel("Nombre de pixels")
plt.show()

# ==========================================================
# PARTIE 9 — Egalisation Histogramme
# ==========================================================
img_equalized = ImageOps.equalize(img_gray)

plt.figure("Egalisation")
plt.subplot(1, 2, 1)
plt.imshow(img_gray, cmap="gray")
plt.title("Avant")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_equalized, cmap="gray")
plt.title("Après égalisation")
plt.axis("off")

plt.show()

img_equalized.save("results/image_egalisee.png")

print("TP terminé avec succès ✅ Toutes les images sont dans le dossier results/")
