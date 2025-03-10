# Bugfix: Tensor Dimension Mismatch in Simplified Entropy Calculation

## Issue Description

The error in the `simplified_batch_compute_entropy` function was a tensor dimension mismatch that occurred during the gradient magnitude calculation:

```
RuntimeError: The size of tensor a (478) must match the size of tensor b (480) at non-singleton dimension 1
```

### Root Cause

The problem was in how the X and Y gradients were calculated and then combined:

1. For a tile of shape [height, width]:
   - X gradient `gx` had shape [height, width-1]
   - Y gradient `gy` had shape [height-1, width]

2. When trying to compute the gradient magnitude with:
   ```python
   grad_mag = torch.sqrt(gx[:, :-1]**2 + gy[:-1, :]**2 + 1e-10)
   ```
   
   - `gx[:, :-1]` produced a tensor of shape [height, width-2]
   - `gy[:-1, :]` produced a tensor of shape [height-2, width-1]

3. These tensors had incompatible shapes, causing the error.

## The Fix

The solution was to ensure both gradient tensors are cropped to compatible dimensions:

```python
# Calculate gradients
gx = tile_tensor[:, 1:] - tile_tensor[:, :-1]  # Shape: [height, width-1]
gy = tile_tensor[1:, :] - tile_tensor[:-1, :]  # Shape: [height-1, width]

# Align dimensions - take common region for both gradients
# This ensures we're using dimensions that are compatible
# The result will be of shape [height-1, width-1]
grad_mag = torch.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2 + 1e-10)
```

This revised code:
1. Properly aligns both gradients to the same shape [height-1, width-1]
2. Adds debugging output when `DEBUG_TIMING` is enabled to verify tensor shapes
3. Includes comments explaining the tensor dimensions for future reference

## Testing the Fix

To test this fix in Google Colab:

1. Pull the latest changes to your Colab environment
2. Run the command:
```bash
!python main.py --input /content/1An41lDIJ6Q-comp.mp4 --output entropy_video.mp4 --simplified --max-frames 50 --debug
```

3. With the `--debug` flag, you'll see additional output showing:
   - The shape of the tile tensor
   - The shape of both gradient tensors

The code should now run without dimension mismatches, and you should see successful processing of all frames.

## Additional Notes

This type of error is common when working with image processing using tensors. The key insights for avoiding similar issues:

1. Always be aware of tensor dimensions when combining operations
2. Add debug output to display tensor shapes during development
3. When working with gradients, be particularly careful about edge effects and dimension alignment

If you're modifying the gradient calculations in the future, remember that:
- For an image of shape [H, W], horizontal gradient is shape [H, W-1]
- For an image of shape [H, W], vertical gradient is shape [H-1, W]
- When combining them, you need to crop to the common region [H-1, W-1]
