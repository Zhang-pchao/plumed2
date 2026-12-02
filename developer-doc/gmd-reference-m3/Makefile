CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror

.PHONY: all clean
all: sampler
sampler: sampler.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
clean:
	rm -f sampler
