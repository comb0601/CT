import cv2
import numpy as np

img = cv2.imread("3.png", cv2.IMREAD_GRAYSCALE)

# ---- 1. 대비/밝기 보정 ----
img_exp = cv2.convertScaleAbs(img, alpha=2.2, beta=50)

# ---- 2. 배경 평탄화 ----
bg = cv2.GaussianBlur(img_exp, (151, 151), 0)
residual = cv2.subtract(bg, img_exp)

# ---- 3. 명암 스트레칭 ----
residual = cv2.normalize(residual, None, 0, 255, cv2.NORM_MINMAX)
residual = cv2.equalizeHist(residual)

# ---- 4. Threshold ----
_, binary = cv2.threshold(residual, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
binary = cv2.bitwise_not(binary)  # 점이 어두운 부분이라면 반전 유지

# ---- 5. 노이즈 제거 ----
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

# ---- 6. 점 크기 키우기 ----
invert = cv2.bitwise_not(binary)  # 팽창 기준을 흰색으로 맞춤
dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
dilated = cv2.dilate(invert, dilate_kernel, iterations=2)
binary = cv2.bitwise_not(dilated)

# ---- 7. 점 중심 검출 ----
# findContours는 흰색 영역을 contour로 인식하므로 다시 반전
detect_img = cv2.bitwise_not(binary)
contours, _ = cv2.findContours(detect_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

centers = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 5:  # 너무 작은 점 무시
        continue
    M = cv2.moments(cnt)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        centers.append((cx, cy))
        cv2.circle(binary, (cx, cy), 5, (128, 128, 128), -1)

# ---- 8. 결과 출력 ----
print(f"Detected {len(centers)} points:")
for i, (x, y) in enumerate(centers, 1):
    print(f"#{i}: (x={x}, y={y})")

# ---- 시각화 저장 ----
cv2.imwrite("2_detected_points.png", binary)
cv2.imshow("detected", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
