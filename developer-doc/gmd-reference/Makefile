CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror
PYTHON ?= python3
CHECK_OUTPUT ?= validation

.PHONY: all check
all: reference_md

reference_md: reference_md.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

check: reference_md
	PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) qualify.py --output $(CHECK_OUTPUT)
