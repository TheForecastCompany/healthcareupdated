# File: project/models/_sarimax_cache.py

# Global cache for best SARIMAX parameters per target
sarimax_params_cache: dict[str, tuple[tuple[int, int, int], tuple[int, int, int, int]]] = {}
