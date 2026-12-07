# Compares images in the provided directories.
# To use: "source ./.venv/bin/activate" (activates custom Python environment) then "python OpenCV.py imageFolderPath1 imageFolderPath2" (runs this Python program).

import sys
from pathlib import Path
import cv2
from PIL import Image
from pixelmatch.contrib.PIL import pixelmatch


# Get commandline arguments
# must 2 directory paths
if len(sys.argv) < 4:
    sys.exit("Usage: python OpenCV.py imageFolderPath1 imageFolderPath2 useCV useThreshold")

# commandline args
path1 = Path(sys.argv[1])
path2 = Path(sys.argv[2])
# useCV: if true, applies CV2's Gaussian blur function to images in folder2
# .lower used because casting to bool only checks if String is empty
useCV = sys.argv[3].lower() == "true" 
useThreshold = True
if len(sys.argv) == 5:
    useThreshold = sys.argv[4].lower() == "true" # default true; if true, use threshold in PixelMatch

def compareImages(image1: Path, image2: Path, useCV: bool, useThreshold: bool = True) -> tuple[int, int, float]:
    """ Compares two images
    args:
        image1 (Path) - a path to the first image.
        image2 (Path) - a path to the second image.
        useCV (bool) - dictates whether to use CV2's Gaussian blur on image2; true means use it.
        useThreshold (bool) - dictates whether to use PixelMatch's threshold; defaults to True (uses it).
    returns:
        (int, int, float) - returns the total number of pixels, the number of different pixels,
        and the accuracy/match of the images (*100 to get percentage).
    """
    if useCV:
        cvImg = cv2.imread(image2)
        if cvImg is None:
            raise RuntimeError("Could not load input image")
        # These values statically match the blur values in our implementations
        # (25, 25) represents the blur diameter of 25 for width and height
        # sigmaX represents the horizontal blur strength
        # sigmaY represents the vertical blur strength
        # borderType=cv2.BORDER_REFLECT_101 reflects the pixel if out-of-bounds
        blurredCVImg = cv2.GaussianBlur(cvImg, (25, 25), sigmaX = 4, sigmaY = 4, borderType=cv2.BORDER_REFLECT_101)
        blurredImgPath = "./cv2BlurredImg.jpg" # temporary location (overwritten in next CV2 blur)
        cv2.imwrite(blurredImgPath, blurredCVImg)
        image2 = Path(blurredImgPath) # image2 now the path to its blurred version

    # load both images as RGBA (PixelMatch requires 'A')
    img1 = Image.open(image1).convert("RGBA")
    img2 = Image.open(image2).convert("RGBA")

    # verify dimensions
    if img1.size != img2.size:
        raise ValueError("Image dimensions do not match")
    
    # Get image size
    width, height = img1.size
    totalPixels = width * height
    
    # Create location for an image consisting of the difference in the two images
    difference = Image.new("RGBA", img1.size)

    # Get threshold
    threshold = 0.1
    if useThreshold == False:
        threshold = 0
    
    # Compare the images using Pixelmatch
    # threshold allows some slight difference in pixel color without counting as a mismatch
    # includeAA anti-aliasing pixels matter
    numDifPixels = pixelmatch(img1, img2, difference, threshold=threshold, includeAA=True)

    # Calculate the matching pixel decimal (*100 = percentage)
    imageAccuracy = 1 - (numDifPixels / totalPixels)

    # if you want to save an image:
    differencePath = Path("./difference_image.jpg")
    differenceImg = difference.convert("RGB") # JPEG requires RGB (RGBA causes an error)
    differenceImg.save(differencePath)

    return (totalPixels, numDifPixels, imageAccuracy)



# Make sure folders have same number of images
path1Iter = path1.iterdir()
path2Iter = path2.iterdir()
path1FileCount = sum(1 for file in path1Iter)
path2FileCount = sum(1 for file in path2Iter)
if path1FileCount != path2FileCount:
    sys.exit(f"Image directories contain different file counts. The first directory contains {path1FileCount}, the second contains {path2FileCount}.")

# Remake the exhausted directory iterators
path1Iter = path1.iterdir()
path2Iter = path2.iterdir()

# Compare all images
imageCount = 0
totalPixels = 0 # from only one per pair
totalDifPixels = 0
totalImageAccuracy = 0
for img1, img2 in zip(path1Iter, path2Iter):
    imageCount += 1
    numPixels, numDifPixels, accuracy = compareImages(img1, img2, useCV, useThreshold)
    totalPixels += numPixels
    totalDifPixels = numDifPixels
    totalImageAccuracy += accuracy

# Get total accuracy
overallAccuracy = totalImageAccuracy / imageCount

# 9. Print results
print(f"Total pixels:      {totalPixels}")
print(f"Different pixels:  {totalDifPixels}")
print(f"Matching pixels:   {totalPixels - totalDifPixels}")
print(f"Accuracy:          {(overallAccuracy * 100):.6f}%")