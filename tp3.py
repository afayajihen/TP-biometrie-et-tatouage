# ==========================================================
# TP03 : Vérification Faciale par LBP + Viola-Jones
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean
import os


class FaceVerificationSystem:

    def __init__(self):

        # Cascade intégrée OpenCV (plus besoin de XML manuel)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        if self.face_cascade.empty():
            print("Erreur chargement cascade")
            exit()

        self.reference_features = None


    # -------------------------------------------------
    # Detection visage
    # -------------------------------------------------
    def detect_face(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return None

        return max(faces, key=lambda r: r[2] * r[3])


    # -------------------------------------------------
    # Extraction LBP
    # -------------------------------------------------
    def extract_lbp_features(self, face):

        face = cv2.resize(face, (128, 128))
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        lbp = np.zeros_like(gray)

        for i in range(1, gray.shape[0] - 1):
            for j in range(1, gray.shape[1] - 1):

                center = gray[i, j]

                code = 0
                code |= (gray[i-1, j-1] >= center) << 7
                code |= (gray[i-1, j] >= center) << 6
                code |= (gray[i-1, j+1] >= center) << 5
                code |= (gray[i, j+1] >= center) << 4
                code |= (gray[i+1, j+1] >= center) << 3
                code |= (gray[i+1, j] >= center) << 2
                code |= (gray[i+1, j-1] >= center) << 1
                code |= (gray[i, j-1] >= center)

                lbp[i, j] = code

        hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)

        return hist


    # -------------------------------------------------
    # Setup reference
    # -------------------------------------------------
    def setup_reference(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            print("Image référence introuvable")
            print(image_path)
            exit()

        face_rect = self.detect_face(image)

        if face_rect is None:
            print("Aucun visage détecté (référence)")
            exit()

        x, y, w, h = face_rect
        face = image[y:y+h, x:x+w]

        self.reference_features = self.extract_lbp_features(face)

        return image, face_rect


    # -------------------------------------------------
    # Verification
    # -------------------------------------------------
    def verify_face(self, image_path, threshold=0.75):

        image = cv2.imread(image_path)

        if image is None:
            print("Image test introuvable")
            print(image_path)
            exit()

        face_rect = self.detect_face(image)

        if face_rect is None:
            print("Aucun visage détecté (test)")
            exit()

        x, y, w, h = face_rect
        face = image[y:y+h, x:x+w]

        features = self.extract_lbp_features(face)

        distance = euclidean(self.reference_features, features)
        similarity = 1 - distance

        decision = "MATCH" if similarity >= threshold else "NO MATCH"

        return image, face_rect, similarity, decision


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":

    reference_image = r"C:\Users\MSI\Desktop\Biométrie & Tatouage\image1.jpeg"
    test_image = r"C:\Users\MSI\Desktop\Biométrie & Tatouage\image2.jpeg"

    system = FaceVerificationSystem()

    ref_img, ref_rect = system.setup_reference(reference_image)
    test_img, test_rect, similarity, decision = system.verify_face(test_image)

    print("\nSimilarity =", similarity)
    print("Decision =", decision)

    x, y, w, h = test_rect

    color = (0, 255, 0) if decision == "MATCH" else (0, 0, 255)

    cv2.rectangle(test_img, (x, y), (x+w, y+h), color, 2)
    cv2.putText(test_img, decision, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
    plt.title("Result: " + decision)
    plt.axis("off")
    plt.show()