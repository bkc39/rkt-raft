{
  lib,
  stdenv,
  fetchurl,
  unzip,
  autoPatchelfHook,
  symlinkJoin,
  zlib,
  cudaPackages,
}:

let
  version = "26.12.0";
  pypi = "https://files.pythonhosted.org/packages";

  wheels = {
    libraft = {
      url = "${pypi}/32/13/52e31340afff1bce0092df24089718b60481eacf74ef1b0755d6986d501b/libraft_cu13-${version}-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "e9579f3497f87d906661b6a0697e04e9ed9f489073d234146a241c7f6ad964de";
    };
    librmm = {
      url = "${pypi}/27/f5/5fc5264d1f9794712f787edcd89f761d191683a1462a6b3933ff035da499/librmm_cu13-${version}-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "51f3a2ae4abc6974d3dbe8e428c90749457e79738d8d95fe2bce00b0a7791fb4";
    };
    rapids_logger = {
      version = "0.3.0";
      url = "${pypi}/68/3a/78f6245eefe6654b7ec2c8e92f168ee63ec4cfb69c10c4ca71dbeffd9aff/rapids_logger-0.3.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "9d9094dd241c4e0f2d0c3bad448871e62f9b915e1ef65db41b0a1cf4473b1066";
    };
    libcuml = {
      url = "${pypi}/18/db/0bebf497872b193423bc03146a316f3251ea5214e5dc55de7dedd72911b4/libcuml_cu13-${version}-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "8b27bca432fc48afa1d225d7e911f39d75b437186baa04252b677cff13db943d";
    };
    libcuvs = {
      url = "${pypi}/b1/42/f8326b9bd23987268bd1d62c32ef1b825469d833a9215a051dae1cb5dc41/libcuvs_cu13-${version}-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "e56178614a3f2b812eb073144a8c8478575b4943fa9ec5489d4c4c617442ce08";
    };
    libnvforest = {
      url = "${pypi}/3d/db/9192efcc29f5a47a8a9680c503942eeb34b55e69cb6ab7f9202612d19c7d/libnvforest_cu13-${version}-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "b16bd28e1bcc1db81f9fcedb24dac5791eecbb670309952e7e6eb143d87f1fe5";
    };
    libkvikio = {
      url = "${pypi}/65/4f/dde507d4ad6c42d239ac02c4df9b659685fcc49145e94373a7d120b02f40/libkvikio_cu13-${version}-py3-none-manylinux_2_28_x86_64.whl";
      sha256 = "962793662dbd980b3b7aa8d0335cd5f58b61ffd5aa62a26fa8612a92b8997665";
    };
    nccl = {
      version = "2.32.3";
      url = "${pypi}/5b/29/6b277e63c92d91f9cb4d1a3a554e148983de39d54baa652bb52c798af78e/nvidia_nccl_cu13-2.32.3-py3-none-manylinux_2_27_x86_64.whl";
      sha256 = "1459723080ac889d73a26edfa3e04383a7928ab31ac8f0ec43b3ea9548b04ff3";
    };
  };

  cudaLibs =
    with cudaPackages;
    map lib.getLib [
      libcublas
      libcurand
      libcusolver
      libcusparse
      libnvjitlink
    ];

  # The prefix keeps the wheel's lib64/ because the CMake configs name it;
  # lib/ is a link so nix's own tooling finds the libraries too.
  wheelPrefix =
    {
      pname,
      wheel,
      root,
      dirs ? [
        "include"
        "lib64"
      ],
      deps ? [ ],
    }:
    stdenv.mkDerivation {
      inherit pname;
      version = wheel.version or version;
      src = fetchurl { inherit (wheel) url sha256; };
      nativeBuildInputs = [
        unzip
        autoPatchelfHook
      ];
      buildInputs = [ stdenv.cc.cc.lib ] ++ deps;
      unpackPhase = ''
        runHook preUnpack
        unzip -q "$src" -d wheel
        runHook postUnpack
      '';
      dontConfigure = true;
      dontBuild = true;
      installPhase = ''
        runHook preInstall
        mkdir -p $out/lib64
        for d in ${lib.concatStringsSep " " dirs}; do
          cp -r wheel/${root}/$d $out/
        done
        for vendored in wheel/*.libs; do
          [ -d "$vendored" ] && cp "$vendored"/* $out/lib64/
        done
        ln -s lib64 $out/lib
        runHook postInstall
      '';
      dontStrip = true;
      dontMoveLib64 = true;
      passthru = { inherit wheel; };
    };

  prefix =
    {
      module,
      dirs ? [
        "include"
        "lib64"
      ],
      deps ? [ ],
    }:
    wheelPrefix {
      pname = "${module}-cu13";
      wheel = wheels.${module};
      root = module;
      inherit dirs deps;
    };

  rapids-logger = prefix { module = "rapids_logger"; };
  librmm = prefix {
    module = "librmm";
    deps = [ rapids-logger ];
  };
  libraft = prefix {
    module = "libraft";
    deps = [
      librmm
      rapids-logger
    ]
    ++ cudaLibs;
  };

  nccl = stdenv.mkDerivation {
    pname = "nccl-cu13";
    inherit (wheels.nccl) version;
    src = fetchurl { inherit (wheels.nccl) url sha256; };
    nativeBuildInputs = [
      unzip
      autoPatchelfHook
    ];
    buildInputs = [ stdenv.cc.cc.lib ];
    unpackPhase = ''
      runHook preUnpack
      unzip -q "$src" -d wheel
      runHook postUnpack
    '';
    dontConfigure = true;
    dontBuild = true;
    installPhase = ''
      runHook preInstall
      mkdir -p $out/lib64
      cp wheel/nvidia/nccl/lib/libnccl.so.2 $out/lib64/
      ln -s lib64 $out/lib
      runHook postInstall
    '';
    dontStrip = true;
    dontMoveLib64 = true;
  };

  # cuVS and KvikIO are internal to libcuml (plan §12), and libnvforest ships
  # its own CCCL headers: they join the prefix for run time only.
  libkvikio = prefix {
    module = "libkvikio";
    dirs = [ "lib64" ];
    deps = [
      rapids-logger
      zlib
    ];
  };
  libcuvs = prefix {
    module = "libcuvs";
    dirs = [ "lib64" ];
    deps = [
      libkvikio
      librmm
      rapids-logger
      nccl
      (lib.getLib cudaPackages.cuda_nvrtc)
    ]
    ++ cudaLibs;
  };
  libnvforest = prefix {
    module = "libnvforest";
    dirs = [ "lib64" ];
    deps = [
      librmm
      rapids-logger
    ];
  };
  libcuml = prefix {
    module = "libcuml";
    deps = [
      libcuvs
      libkvikio
      libnvforest
      libraft
      librmm
      rapids-logger
      (lib.getLib cudaPackages.libcufft)
    ]
    ++ cudaLibs;
  };

  core = symlinkJoin {
    name = "rapids-cu13-${version}";
    paths = [
      libraft
      librmm
      rapids-logger
    ];
    postBuild = ''
      rm $out/lib
      ln -s lib64 $out/lib
    '';
  };
in
symlinkJoin {
  name = "rapids-cuml-cu13-${version}";
  paths = [
    libraft
    librmm
    rapids-logger
    libcuml
    libcuvs
    libkvikio
    libnvforest
    nccl
  ];
  postBuild = ''
    rm $out/lib
    ln -s lib64 $out/lib
  '';
  passthru = {
    inherit
      version
      core
      libraft
      librmm
      rapids-logger
      libcuml
      libcuvs
      libkvikio
      libnvforest
      nccl
      cudaLibs
      wheelPrefix
      ;
    raftVersion = "26.12.00";
    cumlVersion = "26.12.00";
  };
}
