###############################################################################
# IMPORTS
###############################################################################

import sys
from matplotlib.pylab import laplace
import numpy as np
import torch
import cv2
import pandas
import sklearn
import timm
import torchvision
from enum import Enum

class FilterType(Enum):
    BOX = "Box filter"
    GAUSS = "Gaussian filter"
    MEDIAN = "Median filter"
    LAPLACE = "Laplacian filter"
    SHARP_LAPLACE = "Sharpening filter"
    SOBEL_X = "Sobel X"
    SOBEL_Y = "Sobel Y"
    GRAD_MAG = "Gradient Magnitude"
    CUSTOM_2D = "Custom Filter"

def do_filter(image, filter_size, filter_type):
    custom_filter=None
    if filter_type == FilterType.BOX:
        output=cv2.blur(image,(filter_size, filter_size))
    elif filter_type == FilterType.GAUSS:
        output=cv2.GaussianBlur(image,ksize=(filter_size, filter_size), sigmaX=0)
    elif filter_type == FilterType.MEDIAN:
        output=cv2.medianBlur(image, filter_size)
    elif filter_type == FilterType.LAPLACE:
        laplace = cv2.Laplacian(image,
                                ddepth=cv2.CV_64F,
                                ksize= filter_size,
                                scale=0.25)
        output = cv2.convertScaleAbs(laplace, alpha=0.5, beta=127.0) # 0 = gray
        output = cv2.convertScaleAbs(laplace) # 0 = black
    elif filter_type == FilterType.SHARP_LAPLACE:
        laplace = cv2.Laplacian(image,
                                ddepth=cv2.CV_64F,
                                ksize= filter_size,
                                scale=0.25)
        fimage = image.astype("float64")
        fimage -= laplace
        output = cv2.convertScaleAbs(fimage)
    elif filter_type == FilterType.SOBEL_X:
        sobelX = cv2.Sobel( image,
                            cv2.CV_64F,
                            dx=1, dy=0,
                            ksize=filter_size,
                            scale=0.25)
        output = cv2.convertScaleAbs( sobelX,
                                    alpha=0.5,
                                    beta=127.0)
    elif filter_type == FilterType.SOBEL_Y:
        sobelY = cv2.Sobel( image,
                            cv2.CV_64F,
                            dx=0, dy=1,
                            ksize=filter_size,
                            scale=0.25)
        output = cv2.convertScaleAbs(sobelY,
                                    alpha=0.5,
                                    beta=127.0)
    elif filter_type == FilterType.GRAD_MAG:
        grad_image = np.absolute(sobelX) + np.absolute(sobelY)
        output = cv2.convertScaleAbs(grad_image)
    elif filter_type == FilterType.CUSTOM_2D:
        custom_filter = np.zeros((filter_size, filter_size), dtype="float64")
        scale = (2.0*np.pi*5.0) / filter_size
        x_coords = np.arange(filter_size).astype("float64")
        sin_vals = np.sin(x_coords*scale)
        custom_filter[:] = sin_vals
        display_scale = np.sum(np.absolute(custom_filter))
        filter_result = cv2.filter2D(image, cv2.CV_64F, custom_filter)
        output = cv2.convertScaleAbs(filter_result,
                                    alpha=1.0/display_scale,
                                    beta=127.0)
    else:
        print("ERROR: Unknown filter type:", filter_type)
        exit(1)
    return output

###############################################################################
# MAIN
###############################################################################

def main():        
    ###############################################################################
    # PYTORCH
    ###############################################################################
    
    b = torch.rand(5,3)
    print("Random Torch Numbers:")
    print(b)
    print("Do you have Torch CUDA/ROCm?:", torch.cuda.is_available())
    print("Do you have Torch MPS?:", torch.mps.is_available())
    
    ###############################################################################
    # PRINT OUT VERSIONS
    ###############################################################################

    print("Torch:", torch.__version__)
    print("TorchVision:", torchvision.__version__)
    print("timm:", timm.__version__)
    print("Numpy:", np.__version__)
    print("OpenCV:", cv2.__version__)
    print("Pandas:", pandas.__version__)
    print("Scikit-Learn:", sklearn.__version__)
        
    print("FILTERING OPTIONS:")
    for index, item in enumerate(list(FilterType)):
        print(index, "-", item.value)
    filter_type = list(FilterType)[int(input("Enter choice: "))] 
    filter_size = 3
            
    ###############################################################################
    # OPENCV
    ###############################################################################
    
    # Opening video...
    print("Opening the video...")
    video_file = "images/noice.mp4"
    capture = cv2.VideoCapture(video_file) 
                
    # Did we get it?
    if not capture.isOpened():
        print("ERROR: Cannot open the video: %s" % video_file)
        exit(1)

    # While not the escape key...
    ESC_KEY = 27
    key = -1
    while key != ESC_KEY:
        # Get next frame from video
        _, frame = capture.read()
        
        # Loop video
        frame_cnt = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if(frame_cnt != -1 and frame_index == frame_cnt):
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0) 
            
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        output = do_filter(grayscale, filter_size, filter_type)
        
        # Show the image
        cv2.imshow("Video", grayscale)
        cv2.imshow("Filtered", output)

        # Wait 30 milliseconds, and grab any key presses
        key = cv2.waitKey(30)
        
        if key == ord('q'):
            filter_size += 2
            print("Size:", filter_size)
        if key == ord('a'):
            filter_size = max(3, filter_size-2)
            print("Size:", filter_size)

    # Release the capture and destroy the window
    capture.release()
    cv2.destroyAllWindows()

    # Close down...
    print("Closing application...")


# The main function
if __name__ == "__main__": 
    main()
    