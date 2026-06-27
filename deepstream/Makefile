# Makefile to compile the custom YOLO bounding box parser library for DeepStream 6.0.1
TARGET_LIB := libnvds_yoloparser.so
SRCFILES := nvinfer_yolo_parser.cpp

CC := g++
CFLAGS := -Wall -std=c++17 -shared -fPIC -O3

# Include paths for DeepStream SDK and CUDA
CFLAGS += -I/opt/nvidia/deepstream/deepstream-6.0/sources/includes \
          -I/usr/local/cuda/include

all: $(TARGET_LIB)

$(TARGET_LIB): $(SRCFILES)
	$(CC) -o $@ $(SRCFILES) $(CFLAGS)

clean:
	rm -f $(TARGET_LIB)
