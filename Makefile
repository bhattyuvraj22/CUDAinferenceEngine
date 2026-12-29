# New .cpp and .cu files anywhere under src/ are picked up automatically.
CXX  ?= c++
NVCC ?= nvcc

CXXFLAGS  := -std=c++17 -O2 -Wall -Wextra -Isrc -MMD -MP
NVCCFLAGS := -std=c++17 -O3 -arch=sm_75 -Isrc -MMD -MP

CPP_SRCS := $(shell find src -name '*.cpp')
CU_SRCS  := $(shell find src -name '*.cu')
OBJS     := $(CPP_SRCS:%=build/%.o)
LINK     := $(CXX)

# CUDA files are built only where nvcc exists (Kaggle, not the Mac).
ifneq ($(shell command -v $(NVCC) 2>/dev/null),)
ifneq ($(CU_SRCS),)
OBJS     += $(CU_SRCS:%=build/%.o)
CXXFLAGS += -DUSE_CUDA
LINK     := $(NVCC)
endif
endif

build/engine: $(OBJS)
	$(LINK) $^ -o $@

build/%.cpp.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%.cu.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

-include $(OBJS:.o=.d)

.PHONY: run clean
run: build/engine
	./build/engine models/stories15M.bin

clean:
	rm -rf build
