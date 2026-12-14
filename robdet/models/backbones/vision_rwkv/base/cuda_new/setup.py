# Copyright (c) 2025 Shanghai AI Lab.
# Packaging setup.py for robust-detection-baselines.
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="bi_wkv",
    version="1.0.0",
    description="Bi-WKV CUDA extension for Vision-RWKV",
    ext_modules=[
        CUDAExtension(
            name="bi_wkv",
            sources=[
                "bi_wkv.cpp",
                "bi_wkv_kernel.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-res-usage",
                    "--maxrregcount=60",
                    "--use_fast_math",
                    "-O3",
                    "-Xptxas",
                    "-O3",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
