import numpy as np
import cv2 as cv
import time
import numpy as np
import matplotlib.pyplot as plt

def to_uint8(img):
    return np.uint8(img*255)

def to_float(img):
    return np.float32(img)/255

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

if __name__ == "__main__":
    camera = 1
    start = time.time()
    cap = cv.VideoCapture(camera, cv.CAP_DSHOW)
    cap.set(3,1280)
    elapsed_time = time.time()-start
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))


    print(f'Initializing camera {camera} took {elapsed_time:.2f} seconds')
    print(f'Captured image shape: ({h},{w})')

    frame_count = 0
    start = time.time()
    f = 0
    last_key = 'a'
    img_in = 0
    count = 0
    G = cv.imread("tv22.jpg") 
    G = to_float(G)
    


    source_rows, source_cols = h,w   # webcam is source
    target_rows, target_cols = G.shape[:2]
    points_src = np.array([[0, source_rows-1, source_rows-1, 0],[0, 0,source_cols -1, source_cols -1]])
    points_dst = np.array([[145, 296, 305, 86],[749, 749,938, 938]])

    # Generate u  and v arrays
    v,u = np.meshgrid(np.arange(target_cols),np.arange(target_rows))
    u = u.reshape(-1)
    v = v.reshape(-1)
    uvmat = np.array([u,v,[1]*len(u)])

    # Compute transformation H from point correspondences
    H = compute_homography(points_src, points_dst)

    # Invert the transformation H
    H = np.linalg.inv(H)

    # Transform u and v
    FGmat = np.matmul(H,uvmat)
    FGmat = FGmat/FGmat[2] # Notice that we have to divide by the last row to ensure last row is all 0's

    Fa = np.int32(np.clip(FGmat[0],-1,source_rows-1)).reshape(target_rows, target_cols)
    Ga = np.int32(np.clip(FGmat[1],-1,source_cols-1)).reshape(target_rows, target_cols)

   
    
    while True:
        ok, img_in = cap.read()
        count+=1

        if not ok:
            print('Error reading image')
            break


        k = cv.waitKey(1) # Wait to see if a key was pressed
        if k>=0:
            prev_key = last_key
            last_key = chr(k)
            print(last_key,'pressed')

        elif last_key == 'a':
            S = img_in
            S = to_float(S)
            T = S[Fa, Ga]
            mask = np.ones_like(S)
            mask[-1]=0
            mask[:,-1]=0
            mask = mask[Fa, Ga]
            img_out = mask * T + (1 - mask) * G
            img_out = to_uint8(img_out)
        
        elif last_key == 'z':
            break

        cv.imshow('Image',img_out)



    elapsed_time = time.time()-start
    print(f'Captured {count} frames')
    print(f'Capture speed: {count/elapsed_time:.2f} frames per second')
    cap.release()
    cv.destroyAllWindows()