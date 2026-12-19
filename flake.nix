# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
{
  description = "Latent-EditScore: LoRA-the-latent 3D face editor with a verifiable Gate-0 grader";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    alchemy3d = {
      url = "github:libd1/Alchemy3D/0d74142b83ea4f7a24c0c417de769a3489332a3f";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, flake-utils, alchemy3d }:
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;        # CUDA toolkit is unfree
            cudaSupport = true;
          };
        };
        # CPU-only package set for the hermetic checks (no CUDA torch download).
        pkgsCpu = import nixpkgs { inherit system; };
        py = pkgs.python312;

        # The restriction-free check surface needs no GPU and no weights.
        # Light = no torch (grader is pure numpy/scipy/trimesh; byte-compile imports nothing) ->
        # fast and cache-friendly on hosted CI runners. Only the uvraster shim needs torch.
        checkPyLight = pkgsCpu.python312.withPackages (p: [ p.numpy p.scipy p.trimesh p.pytest ]);
        checkPy = pkgsCpu.python312.withPackages (p: [ p.numpy p.scipy p.trimesh p.torch p.pytest ]);

        extensions = pkgs.callPackage ./nix/extensions.nix { python3 = py; };
        uvraster = pkgs.callPackage ./nix/uvraster.nix { python3 = py; };
      in
      {
        packages = {
          inherit (extensions) flex_gemm cumesh o_voxel;
          inherit uvraster;
          default = uvraster;
        };

        devShells.default = pkgs.mkShell {
          packages = [
            (py.withPackages (p: [ p.numpy p.scipy p.trimesh p.torch p.pytest p.tqdm ]))
            extensions.flex_gemm extensions.cumesh extensions.o_voxel uvraster
          ];
          shellHook = ''
            export PYTHONPATH="$PWD:$PWD/uvraster:$PYTHONPATH"
            echo "latent-editscore dev shell. Set A3D_ROOT, HF_HOME, FRONTIER_IT1, ANNY_ROOT for the GPU run."
          '';
        };

        checks = {
          # Hermetic: the true-correspondence grader on a synthetic fixture (no GPU, no data).
          grader-synthetic = pkgs.runCommand "grader-synthetic" { buildInputs = [ checkPyLight ]; } ''
            cd ${self}
            CUDA_VISIBLE_DEVICES="" ${checkPyLight}/bin/python it6/tests/test_grader_synthetic.py
            touch $out
          '';
          # Hermetic: the FOSS nvdiffrast stand-in's own tests.
          uvraster-tests = pkgs.runCommand "uvraster-tests" { buildInputs = [ checkPy ]; } ''
            cd ${self}
            CUDA_VISIBLE_DEVICES="" PYTHONPATH=uvraster ${checkPy}/bin/python -m pytest uvraster/tests/test_uvraster.py -q
            touch $out
          '';
          # Every source file byte-compiles.
          # Bare python (no deps — compileall only parses, never imports), compiling a
          # WRITABLE copy: ${self} is the read-only store, so in-place __pycache__ writes
          # would fail with PermissionError.
          byte-compile = pkgs.runCommand "byte-compile" { } ''
            cp -r --no-preserve=mode,ownership ${self} src
            cd src
            ${pkgsCpu.python312}/bin/python -m compileall -q it6 scripts uvraster *.py
            touch $out
          '';
        };
      });
}
