"""Setuptools build hook that compiles the zero-spill _rdna4_ops HIP/ROCm extension via hipcc."""
import os
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _HIPExtension(Extension):
    def __init__(self, name: str):
        super().__init__(name, sources=[])


class _HIPBuildExt(build_ext):
    def build_extension(self, ext: Extension):
        root = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(root, "python"))
        import build_ext as rdna4_builder

        out_path = os.path.abspath(self.get_ext_fullpath(ext.name))
        rdna4_builder.build(out_path=out_path)


setup(
    ext_modules=[_HIPExtension("rdna4_kernels._rdna4_ops")],
    cmdclass={"build_ext": _HIPBuildExt},
)
