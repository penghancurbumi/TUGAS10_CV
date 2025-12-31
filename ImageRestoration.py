import imageio.v2 as imageio
import numpy as np
import matplotlib.pyplot as plt

# Membaca citra grayscale
image = imageio.imread('image.jpg', mode='F')
image = image.astype(np.float32) / 255.0

# Menambahkan noise Gaussian
mean = 0
variance = 0.01
noise = np.random.normal(mean, np.sqrt(variance), image.shape)
noisy_image = image + noise
noisy_image = np.clip(noisy_image, 0, 1)

# Mean Filter untuk restorasi
def mean_filter(img, kernel_size=3):
    pad = kernel_size // 2
    padded_img = np.pad(img, pad, mode='edge')
    restored = np.zeros_like(img)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded_img[i:i+kernel_size, j:j+kernel_size]
            restored[i, j] = np.mean(region)

    return restored

# Proses restorasi
restored_image = mean_filter(noisy_image, kernel_size=3)

# Menampilkan hasil
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(noisy_image, cmap='gray')
plt.title('Noisy Image (Gaussian)')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(restored_image, cmap='gray')
plt.title('Restored Image (Mean Filter)')
plt.axis('off')

plt.show()