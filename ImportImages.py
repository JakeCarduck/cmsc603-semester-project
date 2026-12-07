# Downloads images into InputImages directory.
# To use: "source ./.venv/bin/activate" (activates custom Python environment) then "python ImportImages.py" (runs this Python program).

import shutil
from pathlib import Path
from datasets import load_dataset
import os



# Dataset folder paths and the number of images for each folder (originally 100, 500, 2000)
# Tiny (10) is for testing image accuracy
dataset_sizes = {
    10: "./ImageAccuracy/Input",
    100: "./InputImages/SmallDataset",
    250: "./InputImages/MediumDataset",
    500: "./InputImages/LargeDataset"
}
sizes = dataset_sizes.keys()
folders = dataset_sizes.values()

# Delete any existing images in the input folders
for folder in folders:
    shutil.rmtree(folder, ignore_errors=True) # delete folder
    Path(folder).mkdir(parents=True) # remake folder (crashes if folder doesn't exist; create parent folder if it doesn't exist)


# from: https://huggingface.co/datasets/prithivMLmods/Realistic-Face-Portrait-1024px
# contains 6.71k 1024x1024 face portraits
dataset = load_dataset("prithivMLmods/Realistic-Face-Portrait-1024px", split="train", streaming=True)
for img_num, sample in enumerate(dataset.take(sum(sizes))):
    # Get actual image
    img = sample["image"]
    # Ensure proper color channels
    img = img.convert("RGB")
    # Ensure proper size
    if img.size != (1024, 1024):
        img = img.resize((1024, 1024))

    # Assign image to one of the datasets
    offset = 0
    for size in sizes:
        i = size + offset
        if img_num < i:
            folder = dataset_sizes[size]
            img.save(f"{folder}/img_{img_num - offset:04d}.jpg", format="JPEG", quality=100)
            break # only save each image to 1 dataset
        offset += size
print("Finished downloading!")

# Clean up (delete dataset and exit) so program doesn't stay running
del dataset
os._exit(0)