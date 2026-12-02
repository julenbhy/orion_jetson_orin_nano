CC=g++
NVCC=/usr/local/cuda/bin/nvcc
CFLAGS=-O3
CUDAINCLUDE=/usr/local/cuda/include/
CUDALIB=/usr/local/cuda/lib64
CUDNNINCLUDE=/usr/include/aarch64-linux-gnu
CUDNNLIB=/usr/lib/aarch64-linux-gnu

utils_sched.o: utils_sched.cpp
	$(NVCC) $(CFLAGS) -Xcompiler  -fPIC -x cu -shared -c utils_sched.cpp -I$(CUDAINCLUDE) -I$(CUDNNINCLUDE) -L$(CUDALIB) -L$(CUDNNLIB) -lcudart  -lcudnn -lcublas -lcublasLt -lpthread

scheduler.o: scheduler.cpp
	$(NVCC) $(CFLAGS) -Xcompiler  -fPIC  -x cu -shared -c scheduler.cpp -I$(CUDAINCLUDE) -I$(CUDNNINCLUDE) -L$(CUDALIB) -L$(CUDNNLIB) -lcudart  -lcudnn -lcublas -lcublasLt -lpthread

scheduler_eval.o: scheduler_eval.cpp
	$(NVCC) $(CFLAGS) -Xcompiler  -fPIC  -x cu -shared -c scheduler_eval.cpp -I$(CUDAINCLUDE) -I$(CUDNNINCLUDE) -L$(CUDALIB) -L$(CUDNNLIB) -lcudart  -lcudnn -lcublas -lcublasLt -lpthread

scheduler_eval.so: scheduler_eval.o utils_sched.o
	 $(CC) $(CFLAGS) -fPIC -shared utils_sched.o scheduler_eval.o -I$(CUDAINCLUDE) -I$(CUDNNINCLUDE) -L$(CUDALIB) -L$(CUDNNLIB) -lcudart -lpthread  -lcudnn -lcublas -lcublasLt -o scheduler_eval.so

all:
	make scheduler_eval.so

clean:
	rm -rf *.o *.so
