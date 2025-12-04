import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('image.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]

# 1. Translation
tx, ty = 50, 80   # shift x, shift y
translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
translated_img = cv2.warpAffine(img, translation_matrix, (w, h))

# 2. Scaling (Zoom)
zoom_img = cv2.resize(img, None, fx=1.5, fy=1.5)

# 3. Shrinking
shrink_img = cv2.resize(img, None, fx=0.5, fy=0.5)

# 4. Rotation (45 degrees)
rotation_matrix = cv2.getRotationMatrix2D((w//2, h//2), 45, 1)
rotated_img = cv2.warpAffine(img, rotation_matrix, (w, h))

# 5. Normal Scaling
scaled_img = cv2.resize(img, (300, 300))

# Plotting
plt.figure(figsize=(12, 10))

plt.subplot(2,3,1); plt.imshow(img); plt.title("Original"); plt.axis('off')
plt.subplot(2,3,2); plt.imshow(translated_img); plt.title("Translated"); plt.axis('off')
plt.subplot(2,3,3); plt.imshow(rotated_img); plt.title("Rotated 45°"); plt.axis('off')

plt.subplot(2,3,4); plt.imshow(scaled_img); plt.title("Scaled (300x300)"); plt.axis('off')
plt.subplot(2,3,5); plt.imshow(shrink_img); plt.title("Shrinking (0.5x)"); plt.axis('off')
plt.subplot(2,3,6); plt.imshow(zoom_img); plt.title("Zooming (1.5x)"); plt.axis('off')

plt.show()
