# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The cgreuse package, with its two binaries, each built with the digest of its sources (which the
package checks before it uses them):

- cgreuse/libcgreuse_hook.so, the hook that jobs preload (csrc/hook.cpp, by cgreuse.build_hook());
- cgreuse._runtime, the PyTorch extension (csrc/runtime.cpp).

The C++ sources go into the package too (cgreuse/csrc): the checks read them. The extension is
built against the PyTorch it runs with, so build without build isolation, where the jobs run:

    pip wheel --no-build-isolation --no-deps -w <dir> .
"""

import os
import shutil
import sys

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
except ImportError:
    sys.exit("cgreuse: build it with the PyTorch it runs with: pip wheel --no-build-isolation")
sys.path.insert(0, os.path.join(HERE, "python"))
import cgreuse  # noqa: E402 (this tree's: build_hook() and the digests of the sources)


class BuildPy(build_py):
    """The package's Python files, and its C++ sources in cgreuse/csrc."""

    def run(self):
        super().run()
        dst = os.path.join(self.build_lib, "cgreuse", "csrc")
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(os.path.join(HERE, "csrc")):
            shutil.copy2(os.path.join(HERE, "csrc", name), dst)


class BuildExt(BuildExtension):
    """The runtime extension, then the hook next to it."""

    def run(self):
        super().run()
        out = os.path.dirname(self.get_ext_fullpath("cgreuse._runtime"))
        cgreuse.build_hook(os.path.join(out, "libcgreuse_hook.so"))


setup(
    package_dir={"": "python"},
    packages=["cgreuse"],
    ext_modules=[
        CUDAExtension(
            "cgreuse._runtime",
            ["csrc/runtime.cpp"],
            extra_compile_args={
                "cxx": [
                    "-O2",
                    f"-DCGREUSE_SOURCES={cgreuse.hook.sources_digest(cgreuse.hook.EXT_SOURCES)}",
                ]
            },
            library_dirs=[os.path.join(CUDA_HOME, "lib64", "stubs")],
            libraries=["cuda"],
        )
    ],
    cmdclass={"build_py": BuildPy, "build_ext": BuildExt},
)
