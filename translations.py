import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def sim_trans(theta=0, dx=0, dy=0, sx=1, sy=1):
    c = np.cos(theta)
    s = np.sin(theta)

    T = np.array([
        [c*sx, -s*sy, dx],
        [s*sx,  c*sy, dy],
        [0,     0,    1]
    ], dtype=float)

    return T

def apply_transform(img, T):
    rows, cols = img.shape[:2]
    M = T[:2, :]  # take first 2 rows only
    transformed = cv.warpAffine(img, M, (cols, rows))
    return transformed

img = cv.imread("mona_lisa_hr.jpg")
img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

plt.imshow(img)
plt.title("Original")
plt.axis("off")
plt.show()

T = sim_trans()
out = apply_transform(img, T)

plt.imshow(out)
plt.title("Identity")
plt.axis("off")
plt.show()

T = sim_trans(sx=1.5)
out = apply_transform(img, T)

plt.imshow(out)
plt.title("Scale X")
plt.axis("off")
plt.show()

T = sim_trans(sy=1.5)
out = apply_transform(img, T)

plt.imshow(out)
plt.title("Scale Y")
plt.axis("off")
plt.show()

T = sim_trans(dx=100, dy=50)
out = apply_transform(img, T)

plt.imshow(out)
plt.title("Translation")
plt.axis("off")
plt.show()

T = sim_trans(theta=np.pi/4)
out = apply_transform(img, T)

plt.imshow(out)
plt.title("Rotation")
plt.axis("off")
plt.show()