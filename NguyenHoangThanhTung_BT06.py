import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1️⃣ Đọc ảnh màu lena.jpg vào biến Img. Hiển thị lên màn hình
Img = cv2.imread('lenna.png')              # đọc ảnh (BGR)
ImgRGB = cv2.cvtColor(Img, cv2.COLOR_BGR2RGB)  # chuyển sang RGB để hiển thị đúng màu
plt.figure(figsize=(6,6))
plt.imshow(ImgRGB)
plt.title('Ảnh màu Lenna (RGB)')
plt.axis('off')
plt.show()

# 2️⃣ Chuyển ảnh sang hệ HSV và hiển thị kênh S
ImgHSV = cv2.cvtColor(Img, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(ImgHSV)

plt.figure(figsize=(6,6))
plt.imshow(S, cmap='gray')
plt.title('Kênh S (Saturation)')
plt.axis('off')
plt.show()

# 3️⃣ Xác định mức xám lớn nhất của kênh S
max_gray_S = np.max(S)
print("Mức xám lớn nhất của kênh S:", max_gray_S)

# 4️⃣ Xác định histogram của kênh V, vẽ Histogram
histV = cv2.calcHist([V], [0], None, [256], [0,256])

plt.figure(figsize=(6,4))
plt.plot(histV, color='purple')
plt.title('Histogram của kênh V (Value)')
plt.xlabel('Mức xám')
plt.ylabel('Số lượng pixel')
plt.grid(True)
plt.show()

# 5️⃣ Làm trơn kênh S theo bộ lọc median 7x7, hiển thị kết quả
ST = cv2.medianBlur(S, 7)

plt.figure(figsize=(6,6))
plt.imshow(ST, cmap='gray')
plt.title('Kênh S sau khi làm trơn bằng Median 7x7')
plt.axis('off')
plt.show()
