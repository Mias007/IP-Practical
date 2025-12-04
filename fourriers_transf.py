import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read image
img = cv2.imread('image.jpg', 0)

# Step 2: Apply DFT
dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
dft_shift = np.fft.fftshift(dft)

# Step 3: Create masks
rows, cols = img.shape
crow, ccol = rows//2, cols//2
mask_lpf = np.zeros((rows, cols, 2), np.uint8)
mask_hpf = np.ones((rows, cols, 2), np.uint8)

# Low-pass radius
r = 40
mask_lpf[crow-r:crow+r, ccol-r:ccol+r] = 1  # center circle pass

# High-pass opposite of low-pass
mask_hpf[crow-r:crow+r, ccol-r:ccol+r] = 0

# Step 4: Apply masks
lpf_dft = dft_shift * mask_lpf
hpf_dft = dft_shift * mask_hpf

# Step 5: Inverse DFT
def inverse_dft(filtered):
    f_ishift = np.fft.ifftshift(filtered)
    img_back = cv2.idft(f_ishift)
    img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])
    return img_back

lpf_img = inverse_dft(lpf_dft)
hpf_img = inverse_dft(hpf_dft)

# Step 6: Display
plt.figure(figsize=(15, 10))

plt.subplot(2,3,1), plt.imshow(img, cmap='gray'), plt.title("Original"), plt.axis('off')
plt.subplot(2,3,2), plt.imshow(lpf_img, cmap='gray'), plt.title("Low Pass Filtered"), plt.axis('off')
plt.subplot(2,3,3), plt.imshow(hpf_img, cmap='gray'), plt.title("High Pass Filtered"), plt.axis('off')

plt.subplot(2,3,4), plt.imshow(mask_lpf[:,:,0], cmap='gray'), plt.title("Low Pass Mask"), plt.axis('off')
plt.subplot(2,3,5), plt.imshow(mask_hpf[:,:,0], cmap='gray'), plt.title("High Pass Mask"), plt.axis('off')

plt.tight_layout()
plt.show()
