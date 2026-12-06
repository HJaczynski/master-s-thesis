"""Shim: D-FINE imports calflops at module import for an optional FLOP print; this runtime never calls it."""


def calculate_flops(*args, **kwargs):
    raise RuntimeError("calflops shim: FLOP counting is not available in this runtime")
