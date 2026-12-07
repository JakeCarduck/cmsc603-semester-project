#!/usr/bin/env bash


# To run: Use "bash TestImageAccuracy.sh" while in this directory



# Activate the local Python environment
source ../.venv/bin/activate

# Get the blurred images for each program (put their time output in trash)
../GaussianBlurSerial ./Input ./Serial > /dev/null 2>&1 # serial implementation
../GaussianBlurParallel ./Input ./GaussianBlurParallel 32 > /dev/null 2>&1 # naive implementation
../GaussianBlurPVB ./Input ./GaussianBlurPVB 32 > /dev/null 2>&1 # final implementation

# Run on each program (just use 1 GPU for each), saving as logs
python ../OpenCV.py ./Serial ./Input True False > Serial_CV_NoThreshold.log # Use CV + no threshold
python ../OpenCV.py ./Serial ./Input True True > Serial_CV_Threshold.log # Use CV + threshold
# compare other implementations to serial (no CV) with no threshold
python ../OpenCV.py ./Serial ./GaussianBlurParallel False False > Serial_Parallel_NoThreshold.log
python ../OpenCV.py ./Serial ./GaussianBlurPVB False False > Serial_PVB_NoThreshold.log
# compare other implementations to serial (no CV) with a threshold
python ../OpenCV.py ./Serial ./GaussianBlurParallel False True > Serial_Parallel_Threshold.log
python ../OpenCV.py ./Serial ./GaussianBlurPVB False True > Serial_PVB_Threshold.log