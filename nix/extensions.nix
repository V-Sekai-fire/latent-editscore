# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
{ lib, python3, fetchFromGitHub, cudaPackages_13, which, gcc12 }:

# The three MIT CUDA extensions the Alchemy3D stack needs, built from source against
# nixpkgs' CUDA-enabled torch (torch>=2.4 satisfies all three). They are installed with
# --no-build-isolation upstream, i.e. compiled against the ambient torch.
let
  py = python3.pkgs;
  cuda = cudaPackages_13;

  # 4090 is sm_89; keep the list small to bound compile time. Override via env if needed.
  archList = "8.9";

  common = {
    format = "setuptools";
    nativeBuildInputs = [
      cuda.cuda_nvcc
      which
      py.setuptools
      py.wheel
    ];
    buildInputs = [
      cuda.cuda_cudart
      cuda.cuda_cccl
      cuda.libcublas
    ];
    propagatedBuildInputs = [ py.torch py.numpy ];
    # torch's cpp_extension needs CUDA_HOME and the arch list; build isolation off.
    env = {
      CUDA_HOME = "${cuda.cuda_nvcc}";
      TORCH_CUDA_ARCH_LIST = archList;
      FORCE_CUDA = "1";
    };
    pythonImportsCheck = [ ];   # imports need a GPU at runtime; don't import at build
    doCheck = false;
    dontUseCmakeConfigure = true;
  };

  flex_gemm = py.buildPythonPackage (common // {
    pname = "flex_gemm";
    version = "1.0.0";
    src = fetchFromGitHub {
      owner = "JeffreyXiang"; repo = "FlexGEMM";
      rev = "6dd94a859c26ee8246888502eada3dd8ad85532e";
      fetchSubmodules = true;
      hash = lib.fakeHash;
    };
    propagatedBuildInputs = common.propagatedBuildInputs ++ [ py.triton py.filelock ];
    meta = { description = "Cross-platform backend for high-performance sparse convolutions"; license = lib.licenses.mit; };
  });

  cumesh = py.buildPythonPackage (common // {
    pname = "cumesh";
    version = "0.0.1";
    src = fetchFromGitHub {
      owner = "JeffreyXiang"; repo = "CuMesh";
      rev = "12289e1062f0603f2f0d0771b02e1395d247f26f";
      fetchSubmodules = true;
      hash = lib.fakeHash;
    };
    propagatedBuildInputs = common.propagatedBuildInputs ++ [ py.tqdm ];
    meta = { description = "CUDA mesh utilities (xatlas-backed)"; license = lib.licenses.mit; };
  });

  o_voxel = py.buildPythonPackage (common // {
    pname = "o_voxel";
    version = "0.0.1";
    # o-voxel lives in a subdirectory of microsoft/TRELLIS.2
    src = fetchFromGitHub {
      owner = "microsoft"; repo = "TRELLIS.2";
      rev = "75fbf0183001ed9876c8dbb35de6b68552ee08bd";
      fetchSubmodules = true;
      hash = lib.fakeHash;
    };
    sourceRoot = "source/o-voxel";
    propagatedBuildInputs = common.propagatedBuildInputs
      ++ [ py.plyfile py.trimesh py.tqdm py.zstandard py.easydict flex_gemm cumesh ];
    meta = { description = "Sparse voxel ops from TRELLIS.2"; license = lib.licenses.mit; };
  });
in
{ inherit flex_gemm cumesh o_voxel; }
