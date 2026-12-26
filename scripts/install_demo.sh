#!/bin/sh
# Installs the packages for the live demo. Vercel runs this (see vercel.json) and so does CI, so the
# tests cover exactly what goes live.
set -e
uv pip install --no-deps -r requirements-demo.txt .

# ONNX Runtime also ships its engine as a separate 33 MB library for C and C++ programs. The Python
# package has its own copy and never loads that one, and Vercel allows 225 MB for the whole site.
rm -f "$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"/onnxruntime/capi/libonnxruntime.so.*
