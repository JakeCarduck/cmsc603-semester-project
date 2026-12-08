# cmsc603-semester-project


## Running the Code
To run code on Athena, change directory into the `SlurmScripts` folder and use `sbatch [slurm_script_file_name]` to run the code. For example:
`sbatch Slurm_GB_Naive_1GPU.sh`
`sbatch Slurm_GB_Naive_2GPU.sh`
`sbatch Slurm_GB_Serial.sh`
`sbatch Slurm_GB_VariableBlock_1GPU.sh`
`sbatch Slurm_GB_VariableBlock_2GPU.sh`

Note that it requires TurboJPEG to work. It should already be one of the directories in the folder submitted, allowing it to be used without needing to be downloaded externally. However, please let our team know if it doesn't work for some reason after being downloaded for submission.



## Running Additional Code

To run any Python scripts, you should be in the source directory and then run `source ./.venv/bin/activate`, which activates a Python environment with the libraries necessary for the scripts to run.

### Refreshing the Datasets (ImportImages.py)
For refreshing the datasets (or getting the new ones), adjust parameters in the ImportImages.py file and then run the program using `python ImportImages.py`.

### Testing Images (OpenCV.py)
To test images, use OpenCV.py. To run it, use `python OpenCV.py imageFolderPath1 imageFolderPath2 useCV`, where useCV is `True` or `False`, representing whether the program should apply the CV2 library's Gaussian blur to the images in `imageFolderPath2`. The program returns the difference in pixels (there is a small threshold that allows a slight difference since CUDA may make errors due to the large amount of pixels and differences in CUDA devices, etc.).

A test for a small sample of images (10) is in the `ImageAccuracy` directory. After changing directory to that directory, simply enter `bash TestImageAccuracy.sh`, and it will run. The outputs are put into `.log ` files in the directory.