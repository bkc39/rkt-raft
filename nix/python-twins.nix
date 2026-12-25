# pylibraft and rmm are patched against the same RAPIDS prefix the shim links,
# so both sides of a parity test load one libraft.so and one librmm.so.
{
  lib,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  zlib,
  rapids,
  cudaPackages,
}:

self: super:

let
  pypi = "https://files.pythonhosted.org/packages";

  cupyCudaLibs =
    with cudaPackages;
    map lib.getLib [
      cuda_nvrtc
      libcublas
      libcufft
      libcurand
      libcusolver
      libcusparse
    ];

  wheel =
    {
      pname,
      version,
      url,
      sha256,
      dependencies ? [ ],
      libs ? [ ],
      extra ? { },
    }:
    self.buildPythonPackage (
      {
        inherit pname version dependencies;
        format = "wheel";
        src = fetchurl { inherit url sha256; };
        nativeBuildInputs = [ autoPatchelfHook ];
        buildInputs = [ stdenv.cc.cc.lib ] ++ libs;
        dontStrip = true;
      }
      // extra
    );

  rapidsWheel =
    {
      libs ? [ ],
      ...
    }@args:
    wheel (
      args
      // {
        libs = [ rapids ] ++ rapids.cudaLibs ++ libs;
        extra = {
          # They also name the RAPIDS loader packages (libraft-cu13 and the
          # rest), whose libraries the native prefixes provide instead, and
          # cudf caps numba below the nixpkgs pin's.
          dontCheckRuntimeDeps = true;
        };
      }
    );

  # cuml imports cudf when it loads, so the twins carry cudf's native
  # libraries; no shim links them.
  libnvcomp = rapids.wheelPrefix {
    pname = "nvcomp-cu13";
    root = "nvidia/libnvcomp";
    dirs = [ "lib64" ];
    wheel = {
      version = "6.0.0.12";
      url = "${pypi}/25/4d/13c2fe98da55aa5155211c3579582bbe1fe17c9b6856d5a4267e4c70ac77/nvidia_libnvcomp_cu13-6.0.0.12-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "d1cf156f7885b9b1ad17ac0059b678e04869466f81207e51fed330f8ffbfcd5a";
    };
  };

  libcudf = rapids.wheelPrefix {
    pname = "libcudf-cu13";
    root = "libcudf";
    dirs = [ "lib64" ];
    deps = [
      rapids
      libnvcomp
      zlib
    ];
    wheel = {
      url = "${pypi}/e5/85/78c5b3418ca45eb1419f5da6a8330fc774d90e12885585d3f38e284c5e28/libcudf_cu13-26.12.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
      sha256 = "456a06e8297f226631ff0049e516047e44bc8a87b6d240484553c7ad0a36054f";
    };
  };

  cudfLibs = [
    libcudf
    libnvcomp
  ];
in
{
  cuda-pathfinder = wheel {
    pname = "cuda-pathfinder";
    version = "1.9.1";
    url = "${pypi}/62/8e/e6101ff068e7e78b362879ffc0c7cbfe68c9742943c9b034f009fe19f88f/cuda_pathfinder-1.9.1-py3-none-any.whl";
    sha256 = "b743c132f90ad2d1e71d43fd28f31ebcde518f943e50fd44aca62b2a80d5230d";
  };

  cuda-bindings = wheel {
    pname = "cuda-bindings";
    version = "13.4.3";
    url = "${pypi}/a3/49/7a3769c43e432b0434dd46424058b47af4347167f0dfca1ecb27e2de92a1/cuda_bindings-13.4.3-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "bbacde6f75665b197016b986164cfdaa33b17515e5e635a63ddb75926aaa71c3";
    dependencies = [ self.cuda-pathfinder ];
  };

  rmm-cu13 = rapidsWheel {
    pname = "rmm-cu13";
    version = "26.12.0";
    url = "${pypi}/8f/f6/db9345f0d0c730e1d30e9f783e0df224af7324185b9d5c4a8f107727c3ec/rmm_cu13-26.12.0-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "639a84c04dac566216a6852e96e9efb911a3aba42d53eb4fe556eb4e5f450be3";
    dependencies = [
      self.cuda-bindings
      self.numpy
    ];
  };

  pylibraft-cu13 = rapidsWheel {
    pname = "pylibraft-cu13";
    version = "26.12.0";
    url = "${pypi}/fd/d6/919007c901b5a0acc3cd7beb9ec9cb2b319fdacc8a52977fc55fab3bbf18/pylibraft_cu13-26.12.0-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "2a58971af6072ae01f6571c923b519b4620351131f067b885985f000a4e77530";
    dependencies = [
      self.cuda-bindings
      self.numpy
      self.rmm-cu13
    ];
  };

  cupy-cuda13x = wheel {
    pname = "cupy-cuda13x";
    version = "14.2.0";
    url = "${pypi}/c2/b8/4f4c4f34fc31ab8d136ed965a919505297974629d9852c50e15bfd616281/cupy_cuda13x-14.2.0-cp314-cp314-manylinux2014_x86_64.whl";
    sha256 = "ff0bdebd1b43c0c6db53095784c787c4e4eae671356cf521c4b7482ed78a1a7e";
    dependencies = [
      self.cuda-pathfinder
      self.numpy
    ];
    libs = cupyCudaLibs;
    extra = {
      # cuTENSOR and NCCL back optional CuPy modules the twins do not use.
      autoPatchelfIgnoreMissingDeps = [
        "libcutensor.so.2"
        "libcutensorMg.so.2"
        "libnccl.so.2"
      ];
    };
  };

  cuda-core = wheel {
    pname = "cuda-core";
    version = "1.2.1";
    url = "${pypi}/4b/68/7482871b9da7d2239f512192339fad405d83af8fb8915319b31afeb42071/cuda_core-1.2.1-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "cfa6b43cd62560f707f11a63d88cefa8f8acf98ccb338a6a747b4a02ff6a0c66";
    dependencies = [
      self.cuda-bindings
      self.cuda-pathfinder
      self.numpy
    ];
  };

  numba-cuda-mlir = wheel {
    pname = "numba-cuda-mlir";
    version = "0.6.1";
    url = "${pypi}/29/bd/071189bc9bc791d9a448f8bb961475b778d2a70898ea2290ef01f98bfdc1/numba_cuda_mlir-0.6.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "a5b73549efcba5a8348a6ed86d59f917f2ddc23db5d8694935641f5226398a24";
    libs = [ zlib ];
    dependencies = [
      self.cuda-bindings
      self.cuda-core
      self.cuda-pathfinder
      self.numpy
    ];
  };

  nvtx = wheel {
    pname = "nvtx";
    version = "0.2.16";
    url = "${pypi}/04/fb/8d570c9cd23eaacebd29064d4f883f3548db90594c21d0e7fc2ea4970112/nvtx-0.2.16-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "f1ce0c2509a6136ceaaebf73bb4b4d20fb741a2852c5c63ae4b6c1e5a5bb8fac";
  };

  treelite = wheel {
    pname = "treelite";
    version = "4.8.1";
    url = "${pypi}/d9/bd/bdf98128649f8ec31eca6608d7a6873e8f614bdbd30daee83e5d052112fa/treelite-4.8.1-py3-none-manylinux_2_28_x86_64.whl";
    sha256 = "fc63ee75e5b262a8b68cb141af169daf702f6da96fc0c661795c49ac75a04607";
    dependencies = [
      self.numpy
      self.packaging
      self.scipy
    ];
  };

  pylibcudf-cu13 = rapidsWheel {
    pname = "pylibcudf-cu13";
    version = "26.12.0";
    url = "${pypi}/a1/20/a5551842d3c9baa020a97834d015b282ee7d0ddc7d347578ba0394d5f109/pylibcudf_cu13-26.12.0-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "6417317d51ced961ec0f5f546a2798beeae8369bbfcaff662c1e652874d76877";
    libs = cudfLibs;
    dependencies = [
      self.cuda-bindings
      self.nvtx
      self.rmm-cu13
    ];
  };

  cudf-cu13 = rapidsWheel {
    pname = "cudf-cu13";
    version = "26.12.0";
    url = "${pypi}/f5/3d/79f5ca2aa9e186519b97c49de3dea70692ef837846411db2d55405752b54/cudf_cu13-26.12.0-cp312-abi3-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl";
    sha256 = "8b77ee88f8959ccef913d8b9120e80665ff67baa27e61a8f50c84a80de93f880";
    libs = cudfLibs;
    dependencies = [
      self.cachetools
      self.cuda-bindings
      self.cupy-cuda13x
      self.fsspec
      self.numba
      self.numba-cuda-mlir
      self.numpy
      self.nvtx
      self.packaging
      self.pandas
      self.pyarrow
      self.pylibcudf-cu13
      self.rich
      self.rmm-cu13
    ];
  };

  nvforest-cu13 = rapidsWheel {
    pname = "nvforest-cu13";
    version = "26.12.0";
    url = "${pypi}/39/40/09eb32189c32a0e78e206bce1a690e42cd765d1648398f772092a50349b2/nvforest_cu13-26.12.0-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "ed1688685e117057ec9cbc042a0461a56b488eec4ff436a5fd5aef5eeb80a107";
    dependencies = [
      self.cuda-bindings
      self.cuda-core
      self.cupy-cuda13x
      self.numpy
      self.pylibraft-cu13
      self.scikit-learn
      self.treelite
    ];
  };

  cuml-cu13 = rapidsWheel {
    pname = "cuml-cu13";
    version = "26.12.0";
    url = "${pypi}/fd/99/ba752fd61981987d3412ac4782d542e7c1783dd0ee9aae39d2652f97f92c/cuml_cu13-26.12.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    sha256 = "c4d77f83146c8b82a8f264a239899bac5a2e125626580fabecfe5126644101ad";
    dependencies = [
      self.cudf-cu13
      self.cuda-bindings
      self.cuda-core
      self.cupy-cuda13x
      self.joblib
      self.numpy
      self.nvforest-cu13
      self.packaging
      self.pylibraft-cu13
      self.rich
      self.rmm-cu13
      self.scikit-learn
      self.scipy
      self.treelite
    ];
  };
}
