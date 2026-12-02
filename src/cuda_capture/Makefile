CC=g++
CUDAINCLUDE=/usr/local/cuda/include/
CUDALIB=/usr/local/cuda/lib64
CUDNNINCLUDE=/usr/include/aarch64-linux-gnu
CUDNNLIB=/usr/lib/aarch64-linux-gnu

libinttemp.so: utils_interc.cpp intercept_cudnn.cpp intercept_cublas.cpp intercept_temp.cpp
	$(CC) -O3 -fPIC -shared utils_interc.cpp intercept_cudnn.cpp intercept_cublas.cpp intercept_temp.cpp -I$(CUDAINCLUDE) -I$(CUDNNINCLUDE) -L$(CUDALIB) -L$(CUDNNLIB) -lcudart  -lcudnn -lcublas -lcublasLt -lpthread -o libinttemp.so

all:
	make libinttemp.so

clean:
	rm -rf *.o libinttemp.so
