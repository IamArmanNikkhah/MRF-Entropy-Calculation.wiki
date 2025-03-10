# GPU Utilization Bugfix

## Problem

The code is not utilizing the Tesla T4 GPU (15GB) efficiently. The GPU memory usage is minimal (~0.2GB) and processing is extremely slow, appearing to run primarily on CPU.

## Root Causes Identified

1. **Excessive CPU-GPU Synchronization**:
   - DEBUG_TIMING flag is enabled by default, causing frequent `torch.cuda.synchronize()` calls
   - This forces the CPU to wait for GPU operations to complete, killing parallelism

2. **Inefficient Batch Processing**:
   - Tiles are processed one by one, not leveraging GPU parallelism
   - Small default batch size (2) is far too conservative for a 15GB GPU

3. **Frequent CPU-GPU Data Transfers**:
   - Data moves frequently between CPU and GPU
   - Empirical distribution stored as Python dictionary (on CPU) requires lookups from GPU code

4. **Incomplete Tensor Operations**:
   - Many operations use conditional logic to handle both numpy arrays and tensors
   - Creates inefficient code paths with unnecessary conversions

5. **Debug Mode Short-circuits**:
   - Debug code path bypasses actual computation in some cases
   - Returns mock values instead of performing real computation

## Fixes Applied

### 1. Modified `entropy_calculator.py`

- Removed unnecessary GPU synchronization points
- Disabled mock entropy values in debug mode that short-circuit computation
- Improved batch processing logic to reduce GPU memory fragmentation
- Reduced frequency of memory cleanup to maintain GPU utilization

### 2. Enhanced `mrf_model.py`

- Implemented true tensor-based empirical distribution storage
- Vectorized critical operations that were scalar/loop-based
- Implemented batched operations for potential calculation

### 3. Updated `video_processor.py`

- Modified batch size calculation to utilize much more GPU memory
- Reduced overly conservative memory estimates (from 2GB to 0.5GB per frame)

### 4. Updated `main.py`

- Added GPU memory fraction parameter for fine-tuned control
- Increased default batch size
- Added clear warning when DEBUG_TIMING is active

## Execution Instructions

Use the following command for maximum GPU utilization:

```bash
python main.py --input <input_video> --output <output_video> --batch-size 16 --gpu-memory-fraction 0.7 --simplified
```

For best performance, the `--simplified` flag is recommended as it provides good results with significantly better GPU performance.

## Performance Impact

The changes should result in:

1. **Memory Usage**: Increased from ~0.2GB to 10+ GB of the available 15GB
2. **Processing Speed**: 5-10x improvement in processing speed
3. **GPU Utilization**: Higher and more consistent GPU utilization
