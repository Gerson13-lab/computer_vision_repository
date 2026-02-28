import numpy as np
from scipy.ndimage import correlate, gaussian_filter
import scipy.ndimage as nd
import os
import cv2 as cv
import time


def to_float(img):
    if img.dtype == 'uint8':
      img = np.float32(img)/255
    return img

def to_unit8(img):
    if img.dtype != 'uint8':
      img = np.uint8(img*255+0.5)
    return img

def gaussian_kernel_2d(size, sigma=1.0): #got from google colab notebook
    ax = np.linspace(-(size - 1) / 2., (size - 1) / 2., size)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sigma))
    kernel = np.outer(gauss, gauss)
    return kernel / kernel.sum()

def gaussian_blur(img, sigma): #got from google colab notebook
    img_out= img.copy()
    for i in range(3):
        img_out[:,:,i] = nd.correlate(img[:,:,i], gaussian_kernel_2d(7,sigma))
    return img_out


if __name__ == "__main__":
    camera = 1 #changed to 1 because am using external camera.
    start = time.time()
    cap = cv.VideoCapture(camera, cv.CAP_DSHOW)
    cap.set(3,1280)
    elapsed_time = time.time()-start
    w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    
    print(f'Initializing camera {camera} took {elapsed_time:.2f} seconds')
    print(f'Captured image shape: ({h},{w})')

    print("Press any of the following characters")
    print("\"+\" increase blur")
    
    print("\"-\" decrease blur")
    print("\"z\" exit")

    count = 0
    frame_count = 0
    start = time.time()
    f = 0
    last_key = 'a' #used to get original image
    img_in = 0
    sigma = 0

    while True:

        count+=1

        prev_img = img_in
        ok, img_in = cap.read()
        img_in = to_float(img_in)
        k = cv.waitKey(1) # Wait to see if a key was pressed

        if k>=0:
            prev_key = last_key
            last_key = chr(k)
            print(last_key,'pressed')

        elif last_key == 'a': #used to break loop incrementation for sigma.
            img_out = img_in
        
        elif last_key == '+':
            sigma+=0.5
            last_key = 'a'
        
        elif last_key == '-':
            if sigma > 0:
                sigma-=0.5
                last_key = 'a'
            else:
                print("Error: Sigma cannot be lower than 0.")
                last_key = 'a'
        elif last_key == 'z':
            break

        if sigma == 0:
            img_out = img_in
        else:
            img_out = gaussian_blur(img_in, sigma)
        
        cv.imshow('Image',img_out)

        
    elapsed_time = time.time()-start
    print(f'Image shape: {img_out.shape}')
    print(f'Captured {count} frames')
    print(f'Capture speed: {count/elapsed_time:.2f} frames per second')
    cap.release()
    cv.destroyAllWindows()
