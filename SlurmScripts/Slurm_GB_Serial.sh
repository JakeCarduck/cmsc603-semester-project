#!/bin/bash
#SBATCH --job-name Slurm_GB_Serial
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 16G
#SBATCH --partition=cpu
#SBATCH --output gb_serial.log

g++ -std=c++17 ../GaussianBlurSerial.cpp -o ../GaussianBlurSerial -I../TurboJPEG/usr/include ../TurboJPEG/usr/lib/x86_64-linux-gnu/libturbojpeg.a

rm -rf ../SerialOutputImages
for dir in "SmallDataset" "MediumDataset" "LargeDataset"; do
    mkdir -p "../SerialOutputImages/${dir}"
done

echo "===== Running Gaussian Blur Serial Implementation (First) ====="

echo "== Small Dataset =="
for i in 1 2 3; do
    ../GaussianBlurSerial ../InputImages/SmallDataset ../SerialOutputImages/SmallDataset    
done

echo "== Medium Dataset =="
for i in 1 2 3; do
    ../GaussianBlurSerial ../InputImages/MediumDataset ../SerialOutputImages/MediumDataset
done

echo "== Large Dataset =="
for i in 1 2 3; do
    ../GaussianBlurSerial ../InputImages/LargeDataset ../SerialOutputImages/LargeDataset
done