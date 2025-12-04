import cv2
import pywt
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('image.jpg', 0)  # grayscale

# Apply 1-level Haar DWT
coeffs = pywt.dwt2(img, 'haar')
LL, (LH, HL, HH) = coeffs

# Display results
plt.figure(figsize=(10, 8))

plt.subplot(2,2,1)
plt.title("Approximation (LL)")
plt.imshow(LL, cmap='gray')
plt.axis('off')

plt.subplot(2,2,2)
plt.title("Horizontal Detail (LH)")
plt.imshow(LH, cmap='gray')
plt.axis('off')

plt.subplot(2,2,3)
plt.title("Vertical Detail (HL)")
plt.imshow(HL, cmap='gray')
plt.axis('off')

plt.subplot(2,2,4)
plt.title("Diagonal Detail (HH)")
plt.imshow(HH, cmap='gray')
plt.axis('off')

plt.show()
