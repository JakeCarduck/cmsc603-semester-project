all: serial naive final
serial: GaussianBlurSerial.cpp
	g++ -std=c++17 GaussianBlurSerial.cpp -o GaussianBlurSerial -I./TurboJpeg/usr/include -L./TurboJPEG/usr/lib/x86_64-linux-gnu -lturbojpeg
naive: GaussianBlurParallel.cu
	nvcc -O3 -std=c++17 -arch=sm_89 GaussianBlurParallel.cu -o GaussianBlurParallel -I./TurboJpeg/usr/include -L./TurboJPEG/usr/lib/x86_64-linux-gnu -lturbojpeg
final: GaussianBlurParallelVariableBlock.cu
	nvcc GaussianBlurParallelVariableBlock.cu -o GaussianBlurPVB -I./TurboJpeg/usr/include -L./TurboJPEG/usr/lib/x86_64-linux-gnu -lturbojpeg
clean:
	rm -f GaussianBlurSerial GaussianBlurParallel GaussianBlurParallelVariableBlock
	rm -rf OutputImages
	mkdir -p OutputImages/SmallDataset OutputImages/MediumDataset OutputImages/LargeDataset