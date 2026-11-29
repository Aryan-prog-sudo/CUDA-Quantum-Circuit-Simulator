NVCC      ?= nvcc
NVCCFLAGS := -O2 -std=c++17
TARGET    := bin/qsim.exe
SRC       := src/main.cu src/gpu_register.cu src/cpu_register.cpp
HEADERS   := src/gpu_register.cuh src/cpu_register.h src/circuits.h

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./run.sh

clean:
	rm -f $(TARGET)

.PHONY: all run clean
