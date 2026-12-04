import cv2
from PIL import Image
from pixelmatch.contrib.PIL import pixelmatch

# 1. Load the original image
img = cv2.imread("TestInput/test.jpg")

if img is None:
    raise RuntimeError("Could not load input image")

# 2. Generate the OpenCV reference
blurred = cv2.GaussianBlur(
    img,
    (13, 13),
    sigmaX=2,
    sigmaY=2,
    borderType=cv2.BORDER_REFLECT_101
)

cv2.imwrite("TestReference/test.png", blurred)

# 3. Load both images as RGBA
img1 = Image.open("TestReference/test.png").convert("RGBA")
img2 = Image.open("TestOutput/test.jpg").convert("RGBA")

# 4. Verify dimensions
if img1.size != img2.size:
    raise ValueError("Image dimensions do not match")

width, height = img1.size
totalPixels = width * height

# 5. Create the difference image
diff = Image.new("RGBA", img1.size)

# 6. Compare images using Pixelmatch
numDiffPixels = pixelmatch(
    img1,
    img2,
    diff,
    threshold=0.1,
    includeAA=True
)

# 7. Calculate matching pixel percentage
accuracy = (1 - numDiffPixels / totalPixels) * 100

# 8. Save the difference image
diff.save("TestReference/diff.png")

# 9. Print results
print(f"Image dimensions: {width}x{height}")
print(f"Total pixels:      {totalPixels}")
print(f"Different pixels:  {numDiffPixels}")
print(f"Matching pixels:   {totalPixels - numDiffPixels}")
print(f"Accuracy:          {accuracy:.6f}%")