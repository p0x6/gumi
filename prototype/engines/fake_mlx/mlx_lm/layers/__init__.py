import os
if os.environ.get("FAKE_MLX_LAYOUT") != "main":
    raise ImportError("mlx_lm.layers does not exist in the 0.32.2 layout")
