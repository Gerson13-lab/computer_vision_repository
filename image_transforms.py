import numpy as np
import cv2 as cv
import time
import numpy as np
from skimage import exposure, color

def to_float(img):
    if img.dtype == 'uint8':
      img = np.float32(img)/255
    return img

def to_unit8(img):
    if img.dtype != 'uint8':
      img = np.uint8(img*255+0.5)
    return img


def gamma_transform(img):
    img_mean = img.mean()
    if img_mean >= 0.5: #overall bright image
        gamma = 0.7
    elif img_mean < 0.5 and img_mean >= 0.3: #overall medium brightness image
        gamma = 1.5
    else: #represents lighter image
        gamma = 2
    return img ** gamma

def histogram_equalization(img):
    hsv = color.rgb2hsv(img)
    b_channel = hsv[:,:, -1]
    img_contrast = b_channel.std() #low std = low contrast = smaller kernel
    if img_contrast <= 0.1: #low contrast 
        k = 8
    elif img_contrast > 0.1 and img_contrast <= 0.2:
        k = 16
    else: #higher contrast
        k = 32 

    hsv[:,:, -1] = exposure.equalize_adapthist(b_channel, kernel_size=k) #got function from colab
    img_out = (color.hsv2rgb(hsv))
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
    print("\"a\" normal image read from the camera")
    
    print("\"b\" Image with gamma transformation")
    print("\"c\" Image with adaptive histogram equalization")
    
    print("\"d\" save image")
    print("\"e\" exit ") 
    
    out_dir = "./" 
    count = 0
    frame_count = 0
    start = time.time()
    f = 0
    last_key = 'a'
    img_in = 0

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

        elif last_key == "a":
            img_out = img_in

        elif last_key == "b":
            mod_image = img_in.copy()
            img_out = gamma_transform(mod_image)

        elif last_key == "c":
            mod_image = img_in.copy()
            img_out = histogram_equalization(mod_image)

        elif last_key == "d":
            outfile = out_dir+'image_'+prev_key+'.jpg'
            cv.imwrite(outfile,np.uint8(img_out*255))
            print(f'saved frame {frame_count} to {outfile}')
            last_key = prev_key
            frame_count+=1

        elif last_key == "e":
            break
        
        cv.imshow('Image',img_out)

    elapsed_time = time.time()-start
    print(f'Image shape: {img_out.shape}')
    print(f'Captured {count} frames')
    print(f'Capture speed: {count/elapsed_time:.2f} frames per second')
    cap.release()
    cv.destroyAllWindows()
    
