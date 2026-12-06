# Downloads images into InputImages directory
# To use: "./.venv/bin/activate" (activates custom Python environment) then "python ImportImages.py" (runs this Python program)

import shutil
from pathlib import Path
from datasets import load_dataset



# Dataset folder paths and the number of images for each folder
dataset_sizes = {
    100: "./InputImages/SmallDataset",
    500: "./InputImages/MediumDataset",
    2000: "./InputImages/LargeDataset"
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