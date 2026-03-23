import numpy as np
import matplotlib.pyplot as plt

def compute_homography(points_src, points_dst):
    A = np.zeros((8, 9))
    for i in range(4):
        x, y = points_src[0, i], points_src[1 ,i]
        x_prime, y_prime = points_dst[0, i], points_dst[1, i]
        A[2 * i] = [-x, -y, -1, 0, 0, 0, x_prime * x, x_prime * y, x_prime]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, y_prime * x, y_prime * y, y_prime]

    # Solve Ah = 0 using SVD
    U, S, V = np.linalg.svd(A)
    # h is the last column of V (or last row of V transpose)
    h = V[-1, :]

    # Reshape h into a 3x3 matrix
    H = h.reshape((3, 3))

    return H



S = plt.imread('vll_utep.jpg')
S = S/np.max(S)
S[-1]= 0
S[:,-1]= 0
print(f'{S.shape = }')
G = plt.imread('guernica2.jpg')
G = G/np.max(G)
print(f'{G.shape = }')


# Set target image size
target_rows, target_cols = G.shape[:-1]
source_rows, source_cols = S.shape[:-1]

# Specify point correspondences

points_src = np.array([[0, source_rows-1, source_rows-1, 0],[0, 0,source_cols -1, source_cols -1]])
points_dst = np.array([[37, 1330, 1070, 562],[72, 79,832, 828]])

# Generate u  and v arrays
v,u = np.meshgrid(np.arange(target_cols),np.arange(target_rows))
u = u.reshape(-1)
v = v.reshape(-1)
uvmat = np.array([u,v,[1]*len(u)])
print(f'{uvmat.shape = }')

# Compute transformation H from point correspondences
H = compute_homography(points_src, points_dst)

# Invert the transformation H
H = np.linalg.inv(H)

# Transform u and v
FGmat = np.matmul(H,uvmat)
FGmat = FGmat/FGmat[2] # Notice that we have to divide by the last row to ensure last row is all 0's

Fa = np.int32(np.clip(FGmat[0],-1,source_rows-1)).reshape(target_rows, target_cols)
Ga = np.int32(np.clip(FGmat[1],-1,source_cols-1)).reshape(target_rows, target_cols)

# Obtain target T from source S and transformation arrays Fa and Ga
T = S[Fa, Ga]
mask =  np.ones_like(S)
plt.imshow(T)
plt.show()
mask[-1]=0
mask[:,-1]=0
mask = mask[Fa, Ga]


# Display and save target image T
plt.imshow(mask)
print(f'{mask.shape = }')
plt.show()

R =  T + (1-mask)*G

