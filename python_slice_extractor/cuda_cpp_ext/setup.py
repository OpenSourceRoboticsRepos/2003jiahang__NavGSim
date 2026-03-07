#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

import pybind11


class CUDAExt(build_ext):
    def build_extension(self, ext: Extension):
        if not ext.sources or not ext.sources[0].endswith('.cu'):
            return super().build_extension(ext)

        source = Path(ext.sources[0]).resolve()
        build_temp = Path(self.build_temp)
        build_temp.mkdir(parents=True, exist_ok=True)

        obj_path = build_temp / f"{ext.name}.o"
        ext_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        ext_path.parent.mkdir(parents=True, exist_ok=True)

        py_include = sysconfig.get_paths()["include"]
        include_dirs = [
            py_include,
            pybind11.get_include(),
            pybind11.get_include(user=True),
        ] + list(ext.include_dirs or [])

        inc_flags = [f"-I{d}" for d in include_dirs]

        nvcc = os.environ.get("NVCC", "nvcc")
        cflags = [
            "-O3",
            "-std=c++17",
            "--compiler-options",
            "-fPIC",
        ]

        compile_cmd = [nvcc, "-c", str(source), "-o", str(obj_path), *inc_flags, *cflags]
        link_cmd = [
            nvcc,
            "-shared",
            str(obj_path),
            "-o",
            str(ext_path),
            "-lcudart",
        ]

        print("[CUDAExt] compile:", " ".join(compile_cmd))
        subprocess.check_call(compile_cmd)
        print("[CUDAExt] link:", " ".join(link_cmd))
        subprocess.check_call(link_cmd)


ext_modules = [
    Extension(
        "slice_cuda_ext",
        sources=["slice_cuda_ext.cu"],
        include_dirs=[],
    )
]

setup(
    name="slice_cuda_ext",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": CUDAExt},
)
