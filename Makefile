all: serial naive final
serial: GaussianBlurSerial.cpp
	g++ -std=c++17 GaussianBlurSerial.cpp -o GaussianBlurSerial -I./TurboJPEG/usr/include ./TurboJPEG/usr/lib/x86_64-linux-gnu/libturbojpeg.a
naive: GaussianBlurParallel.cu
	nvcc -O3 -std=c++17 -arch=native GaussianBlurParallel.cu -o GaussianBlurParallel -I./TurboJPEG/usr/include ./TurboJPEG/usr/lib/x86_64-linux-gnu/libturbojpeg.a
final: GaussianBlurParallelVariableBlock.cu
	nvcc -O3 -std=c++17 -arch=native GaussianBlurParallelVariableBlock.cu -o GaussianBlurPVB -I./TurboJPEG/usr/include ./TurboJPEG/usr/lib/x86_64-linux-gnu/libturbojpeg.a
clean:
	rm -f GaussianBlurSerial GaussianBlurParallel GaussianBlurParallelVariableBlock
	rm -rf OutputImages
	mkdir -p OutputImages/SmallDataset OutputImages/MediumDataset OutputImages/LargeDataset