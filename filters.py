import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('image.jpg', cv2.IMREAD_GRAYSCALE)

# -----------------------
# Smoothing Filters
# -----------------------

# 1. Average Filter
avg_filter = cv2.blur(img, (5, 5))

# 2. Gaussian Filter
gaussian_filter = cv2.GaussianBlur(img, (5, 5), 0)

# -----------------------
# Sharpening Filters
# -----------------------

# 3. Laplacian Filter
laplacian = cv2.Laplacian(img, cv2.CV_64F)
laplacian = cv2.convertScaleAbs(laplacian)

# 4. Sobel Filter
sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0)
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1)
sobel = cv2.convertScaleAbs(sobel_x + sobel_y)

# -----------------------
# Order Statistics Filter
# -----------------------

# 5. Median Filter
median_filter = cv2.medianBlur(img, 5)

# -----------------------
# Display Results
# -----------------------

titles = ["Original", "Average Filter", "Gaussian Filter",
          "Laplacian (Sharpen)", "Sobel (Edges)", "Median Filter"]

images = [img, avg_filter, gaussian_filter, laplacian, sobel, median_filter]

plt.figure(figsize=(14, 10))
for i in range(6):
    plt.subplot(2, 3, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()
