# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
{ lib, python3 }:

# The FOSS, plain-torch nvdiffrast stand-in (RasterizeCudaContext / rasterize /
# interpolate) plus the empty nvdiffrec_render shim. No NVIDIA code, no CUDA build.
python3.pkgs.buildPythonPackage {
  pname = "uvraster-nvdiffrast";
  version = "0";
  src = ../uvraster;
  format = "other";

  propagatedBuildInputs = with python3.pkgs; [ torch numpy trimesh ];

  installPhase = ''
    runHook preInstall
    d="$out/${python3.sitePackages}"
    mkdir -p "$d"
    cp -r nvdiffrast "$d/"
    cp -r shims/nvdiffrec_render "$d/"
    runHook postInstall
  '';

  doCheck = false;
  meta = {
    description = "Plain-torch nvdiffrast UV-rasterizer stand-in (MIT, no NVIDIA code)";
    license = lib.licenses.mit;
  };
}
