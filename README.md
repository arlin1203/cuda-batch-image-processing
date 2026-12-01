# CUDA Batch Image Processing

A GPU-accelerated batch image processing pipeline built using **NVIDIA CUDA** and **NVIDIA Performance Primitives (NPP)**. This project demonstrates asynchronous GPU processing, parallel image filtering, pixel normalization, and per-frame mean intensity calculation.

## Overview

This application processes multiple grayscale image frames using CUDA and NVIDIA NPP. It uses GPU parallelism to perform image-processing operations efficiently while reducing unnecessary CPU-GPU synchronization.

By default, the application processes **256 frames**, each with a resolution of **64 × 64 pixels**, resulting in a total of **1,048,576 pixels**.

The processing pipeline uses a dedicated CUDA stream to execute memory transfers, image filtering, and custom CUDA kernels asynchronously.

## Features

- GPU-accelerated batch image processing using CUDA.
- NVIDIA NPP integration for image filtering.
- Asynchronous execution using CUDA streams.
- 3 × 3 box filtering with NPP.
- Custom CUDA kernel for pixel normalization.
- Per-frame mean intensity calculation.
- Asynchronous CPU-GPU memory transfers.
- Command-line configuration for batch processing.
- CSV output containing frame-wise mean intensity values.
- PGM image output for visual inspection.
- Execution-time measurement and logging.

## Pipeline Architecture

The application follows these processing stages:

1. **Host Batch Preparation:** Allocates and initializes host memory for multiple grayscale image frames.

2. **GPU Memory Allocation:** Allocates device memory for input frames, filtered images, and calculated results.

3. **Asynchronous Host-to-Device Transfer:** Transfers image data from CPU memory to GPU memory using `cudaMemcpyAsync()`.

4. **NPP Image Filtering:** Applies a 3 × 3 box filter using `nppiFilterBox_8u_C1R_Ctx()`.

5. **CUDA Kernel Execution:** Executes a custom `__global__` CUDA kernel to normalize pixel values and calculate mean intensity for each frame.

6. **Device-to-Host Transfer:** Copies the processed results back to host memory.

7. **Output Generation:** Saves frame-wise mean intensity values in CSV format, exports a sample filtered image in PGM format, and records execution metrics.

## Technologies Used

- CUDA C++
- NVIDIA CUDA Toolkit
- NVIDIA Performance Primitives (NPP)
- CUDA Runtime API
- CUDA Streams
- C++17
- Makefile
- Linux / Google Colab
- NVIDIA GPU

## Project Structure

```text
cuda-batch-image-processing/
│
├── src/
│   └── batch_processor.cu
│
├── results/
│   ├── execution_log.txt
│   ├── frame_means.csv
│   └── sample_frame_0_filtered.pgm
│
├── Makefile
├── run.sh
├── INSTALL
└── README.md
```

## Requirements

The following tools and libraries are required:

- NVIDIA CUDA Toolkit
- NVIDIA-compatible GPU
- NVIDIA NPP libraries
- C++17-compatible compiler
- GNU Make
- Linux environment

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/cuda-batch-image-processing.git
```

Navigate into the project directory:

```bash
cd cuda-batch-image-processing
```

Make the execution script executable:

```bash
chmod +x run.sh
```

## Build and Execution

### Option 1: Run using the shell script

```bash
./run.sh
```

The script builds and executes the application and generates output files inside the `results/` directory.

### Option 2: Build using Makefile

```bash
make
```

Execute the program:

```bash
./batch_processor
```

### Option 3: Direct CUDA compilation

```bash
mkdir -p results

nvcc -std=c++17 -O2 \
-I/usr/local/cuda/include \
src/batch_processor.cu \
-o batch_processor \
-L/usr/local/cuda/lib64 \
-lcudart -lnppif -lnppc
```

Run the application:

```bash
./batch_processor
```

### Clean compiled files

```bash
make clean
```

## Command-Line Configuration

The application supports command-line arguments to configure batch processing parameters, including frame count and image dimensions.

Run the following command to view the supported options:

```bash
./batch_processor --help
```

Refer to the source code for the exact available argument names and default values.

Default configuration:

| Parameter | Value |
|---|---:|
| Number of frames | 256 |
| Frame width | 64 |
| Frame height | 64 |
| Pixels per frame | 4,096 |
| Total pixels | 1,048,576 |
| Filter size | 3 × 3 |
| CUDA execution | Asynchronous |

## CUDA and NPP Implementation

The project uses CUDA streams to organize asynchronous GPU operations.

The NPP box filter is configured with an explicit `NppStreamContext`, associated with the CUDA stream used by the application.

The custom CUDA kernel performs pixel normalization and calculates mean intensity values for individual frames.

The implementation demonstrates GPU memory management, parallel thread execution, stream-based processing, and efficient image-processing workflows.

## Sample Execution Results

The following results are from the documented NVIDIA Tesla T4 execution environment.

| Metric | Result |
|---|---:|
| GPU | NVIDIA Tesla T4 |
| CUDA Toolkit | 13.0 |
| Batch frame count | 256 |
| Image resolution | 64 × 64 |
| Total pixels processed | 1,048,576 |
| GPU pipeline elapsed time | 25.5945 ms |
| Aggregate filtered mean intensity | 127.019 |

*Performance measurements may vary depending on GPU hardware, CUDA version, and system configuration.*

## Generated Output Files

The application generates the following artifacts inside the `results/` directory:

### 1. execution_log.txt

Contains the execution summary, batch configuration, total pixel count, aggregate mean intensity, and GPU execution time.

### 2. frame_means.csv

Stores the calculated mean intensity for each processed frame.

The CSV contains:

- Frame index
- Mean intensity

### 3. sample_frame_0_filtered.pgm

Contains a sample filtered grayscale image from the processed batch in PGM format.

## Learning Outcomes

Through this project, I gained practical experience in:

- CUDA C++ programming and GPU acceleration.
- Understanding CUDA grids, blocks, and threads.
- GPU memory allocation and management.
- Asynchronous memory transfers.
- CUDA stream management.
- NVIDIA NPP image-processing functions.
- Developing custom CUDA kernels.
- Measuring GPU execution performance.
- Processing image batches using parallel computing.

## Conclusion

This project demonstrates how CUDA and NVIDIA Performance Primitives can be combined to develop an asynchronous GPU-accelerated image-processing pipeline. By processing multiple image frames in parallel, the application provides practical experience with GPU computing, memory management, CUDA streams, and image-processing optimization.

The project helped strengthen my understanding of parallel programming and the application of GPU acceleration to computationally intensive image-processing tasks.



---

**Project:** CUDA Batch Image Processing

**Domain:** GPU Computing | Parallel Programming | Image Processing
