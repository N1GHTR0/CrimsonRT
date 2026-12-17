"""Setuptools build hook that compiles the _rdna4_ops and _int8_ops HIP/ROCm extensions via hipcc."""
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
        rdna4_builder.build(out_path=out_path, name=ext.name.split(".")[-1])


setup(
    ext_modules=[_HIPExtension("rdna4_kernels._rdna4_ops"), _HIPExtension("rdna4_kernels._int8_ops")],
    cmdclass={"build_ext": _HIPBuildExt},
)
