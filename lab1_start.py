import numpy as np
import cv2 as cv
import time

def to_uint8(img):
    return np.uint8(img*255)

def to_float(img):
    return np.float32(img)/255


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

    print("Press any of the following characters")
    print("\"a\" normal image read from the camera")
    
    print("\"b\" gray level version of image")
    print("\"c\" negative of gray level version of image")
    
    print("\"d\" red channel of image")
    print("\"e\" green channel of image")
    print("\"f\" blue channel of image")
    
    print("\"g\" red version of image")
    print("\"h\" green version of image")
    print("\"i\" blue version of image")
    
    print("\"j\" swapped-channel version of image")
    print("\"k\" mirrored version of image")
    print("\"l\" upside-down version of image")

    print("\"m\"  image blended with previously displayed image")
    print("\"n\"  image blended with mask")
    
    print("\"o\" zoomed version of image")
    print("\"p\" highlighted version of image")
    print("\"q\" image with added salt and peper noise")
    print("\"r\" motion detection version of image")
    print("\"s\" image with overlaid box surrounding brightest pixel")
    
    print("\"t\" image with overlaid binary mask")
    print("\"u\" image with overlaid negative of binary mask")
    print("\"v\" subsampled image containing only even-numbered rows")
    print("\"w\" subsampled image containing only even-numbered columns")
    print("\"x\" subsampled image containing only even-numbered rows and columns")

    print("\"y\" to save to a file the image being displayed")
    print("\"z\" to quit the program")

    out_dir = '.\\frames_lab1\\'
    count = 0
    frame_count = 0
    start = time.time()
    f = 0
    last_key = 'a'
    img_in = 0
    logo = cv.imread('utep_logo_bw.png')
    print(logo.shape)
    logo = to_float(cv.resize(logo, (w,h)))
    
    # Uncomment to see the UTEP logo
    # cv.imshow('Logo',logo)

    while True:

        count+=1

        prev_img = img_in # Save previous image
        ok, img_in = cap.read()
        
        if not ok:
            print('Error reading image')
            break
        img_in = to_float(img_in)
        
        k = cv.waitKey(1) # Wait to see if a key was pressed
        if k>=0:
            prev_key = last_key
            last_key = chr(k)
            print(last_key,'pressed')

        elif last_key == 'a':
            img_out = img_in
            
        elif last_key == 'b':
            gray_img = img_in.copy()
            gray_img = (gray_img[:,:,0] + gray_img[:,:,1] + gray_img[:,:,2]) / 3 #get avg of all channels
            img_out = gray_img

        elif last_key == 'c':
            gray_img = img_in.copy()
            gray_img = (gray_img[:,:,0] + gray_img[:,:,1] + gray_img[:,:,2]) / 3 #get avg of all channels 
            img_out = 1-gray_img
            
        elif last_key == 'd':
            red_channel = img_in.copy()
            img_out = red_channel[:,:,-1] #BGR

        elif last_key == "e":
            green_channel = img_in.copy()
            img_out = green_channel[:,:,1] #only green channel

        elif last_key == 'f':
            blue_channel = img_in.copy()
            img_out = blue_channel[:,:,0] #only blue channel
            
        elif last_key == 'g':
            red_img = img_in.copy()
            red_img[:,:,:2] = 0 #0 except red channel
            img_out = red_img

        elif last_key == 'h':
            green_img = img_in.copy()
            green_img[:,:,::2] = 0 #0 except green channel
            img_out = green_img

        elif last_key == 'i':
            blue_img = img_in.copy()
            blue_img[:,:,1:]=0
            img_out = blue_img
            
        elif last_key == 'j':
            img_out = img_in[:, :, [2, 1, 0]]
            
        elif last_key == 'k':
            img_out = img_in[:,::-1,:] #gets all entries but reverses colms.

        elif last_key == 'l':
            img_out = img_in[::-1,:,:] #flips rows in all channels.

        elif last_key == 'm':
            prev_img = img_in[::-1,:,:]
            img_out = (img_in + prev_img) /2 #add both images and average out.

        elif last_key == 'n':
            mask_low = logo[:,:,0]   # takes one channel.
            new_img = img_in.copy()
            new_img[:,:,0] = (new_img[:,:,0] + mask_low) / 2 #add each channel since dimensions did not match
            new_img[:,:,1] = (new_img[:,:,1] + mask_low) / 2
            new_img[:,:,2] = (new_img[:,:,2] + mask_low) / 2
            img_out = new_img

 
        elif last_key == 'o':
            zoomed_img = img_in.copy()
            rows = zoomed_img.shape[0]
            colms = zoomed_img.shape[1]
            start_rows = rows // 3
            start_colms = colms //3
            img_out = zoomed_img[start_rows:rows-30, start_colms:colms-30,:] #gets middle part of frame

        elif last_key == 'p':
            highlighted_img = img_in.copy()
            avg_val = np.mean(img_in)
            rows = highlighted_img.shape[0]
            colms = highlighted_img.shape[1]
            start_rows = rows // 3
            start_colms = colms //3
            highlighted_img[start_rows:rows-30, start_colms:colms-30,:] += avg_val 
            img_out = highlighted_img #adding values makes pictures brighter.

        elif last_key == 'q':
            #tried making white and black spots as random as possible
            salt_pepper = img_in.copy()
            salt_pepper[::2,::5, :] = 255
            salt_pepper[:,1::5,:] =0
            img_out = salt_pepper

        elif last_key == 'r': 
           img_motion = np.zeros(img_in.shape, dtype=np.uint8)
           motion = (img_in[:,:,0] == img_out[:,:,0]) | \
            (img_in[:,:,1] == img_out[:,:,1]) | \
            (img_in[:,:,2] == img_out[:,:,2]) 
           img_motion[motion] = [255, 255, 255]
           img_in = img_out
           img_out = img_motion  

        elif last_key == 's':
            idx = np.argmax(img_in)
            row, col, ch = np.unravel_index(idx, img_in.shape)
            highlighted_pixel = img_in.copy()
            highlighted_pixel[row-30:row+30, col-30:col+30, :] = 255
            img_out = img_in

        elif last_key == 't': 
            mask = logo.copy()
            img_out = (mask * img_in)

        elif last_key == 'u': 
            mask = logo.copy()
            mask_neg = 1-mask #neg of the image to flip colors
            img_out = img_in * mask_neg

        elif last_key == 'v':
            even_rows = img_in.copy()
            img_out = even_rows[::2,:,:] #only even rows with step 2

        elif last_key == 'w':
            even_colms = img_in.copy()
            img_out = even_colms[:,::2,:]

        elif last_key == 'x':
            even_rows_colms = img_in.copy()
            img_out  = even_rows_colms[::2,::2,:] #adding steps on both.

        elif last_key == 'y':
            outfile = out_dir+'image_'+prev_key+'.jpg'
            cv.imwrite(outfile,np.uint8(img_out*255))
            print(f'saved frame {frame_count} to {outfile}')
            last_key = prev_key
            frame_count+=1
            
        if last_key == 'z':
            break

        cv.imshow('Image',img_out)
            
    elapsed_time = time.time()-start
    print(f'Image shape: {img_out.shape}')
    print(f'Captured {count} frames')
    print(f'Capture speed: {count/elapsed_time:.2f} frames per second')
    cap.release()
    cv.destroyAllWindows()

