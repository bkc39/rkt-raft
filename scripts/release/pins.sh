# shellcheck shell=bash
# shellcheck disable=SC2034

RELEASE_BUILD_IMAGE="nvidia/cuda:13.2.1-devel-rockylinux8@sha256:826d035d433c935c86ecabd0b108fee87389e005b3fd8b4d1152f7bfcebe3a4a"
RELEASE_LOAD_IMAGE="quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae"
RELEASE_GCC_TOOLSET=14
RELEASE_DNF_PACKAGES="gcc-toolset-14-gcc-c++-14.2.1-11.el8_10.x86_64 jq-1.6-12.el8_10.x86_64"

RELEASE_CUDA_ARCHITECTURES="75-real;80-real;86-real;90a-real;100f-real;120a-real;120"

RELEASE_GLIBC_MAX=2.28
RELEASE_GLIBCXX_MAX=3.4.25
RELEASE_SHIPPED="libraftrkt.so librmm.so librapids_logger.so"
RELEASE_LICENSES="LICENSE LICENSE.librmm LICENSE.rapids_logger NOTICE"
RELEASE_SHIM_NEEDED="libcublas.so.13 libcublasLt.so.13 librapids_logger.so librmm.so"
RELEASE_LIBC_FAMILY="ld-linux-x86-64.so.2 libc.so.6 libdl.so.2 libgcc_s.so.1 libm.so.6 libpthread.so.0 librt.so.1 libstdc++.so.6"

RELEASE_PYPI="https://files.pythonhosted.org/packages"

RELEASE_WHEEL_LIBRAFT="$RELEASE_PYPI/32/13/52e31340afff1bce0092df24089718b60481eacf74ef1b0755d6986d501b/libraft_cu13-26.12.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
RELEASE_WHEEL_LIBRAFT_SHA256="e9579f3497f87d906661b6a0697e04e9ed9f489073d234146a241c7f6ad964de"
RELEASE_WHEEL_LIBRMM="$RELEASE_PYPI/27/f5/5fc5264d1f9794712f787edcd89f761d191683a1462a6b3933ff035da499/librmm_cu13-26.12.0-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl"
RELEASE_WHEEL_LIBRMM_SHA256="51f3a2ae4abc6974d3dbe8e428c90749457e79738d8d95fe2bce00b0a7791fb4"
RELEASE_WHEEL_RAPIDS_LOGGER="$RELEASE_PYPI/68/3a/78f6245eefe6654b7ec2c8e92f168ee63ec4cfb69c10c4ca71dbeffd9aff/rapids_logger-0.3.0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
RELEASE_WHEEL_RAPIDS_LOGGER_SHA256="9d9094dd241c4e0f2d0c3bad448871e62f9b915e1ef65db41b0a1cf4473b1066"
RELEASE_WHEEL_CUBLAS="$RELEASE_PYPI/3d/ec/c9b2998aebe3149dee2769e501257e048c8701de51263925f4dff76ddedc/nvidia_cublas-13.4.0.1-py3-none-manylinux_2_27_x86_64.whl"
RELEASE_WHEEL_CUBLAS_SHA256="53bf22e2ccbf644db74b6cc21cea7f5efb1a52aa64515438b430abbd05af4106"

RELEASE_RACKET="https://download.racket-lang.org/releases/9.3/installers/racket-9.3-x86_64-linux-buster-cs.sh"
RELEASE_RACKET_SHA256="30dc59d9b5af083eacf793253d35782c5231e8bfb7a7331fe32ccd9a41fd792f"
RELEASE_RACKET_CATALOGS="https://download.racket-lang.org/releases/9.3/catalog/ https://pkgs.racket-lang.org"

RELEASE_NATIVE_PACKAGE=raft-x86_64-linux
RELEASE_DOWNLOADS="https://github.com/bkc39/rkt-raft/releases/download"

RELEASE_CMAKE="https://github.com/Kitware/CMake/releases/download/v4.1.2/cmake-4.1.2-linux-x86_64.tar.gz"
RELEASE_CMAKE_SHA256="773cc679c3a7395413bd096523f8e5d6c39f8718af4e12eb4e4195f72f35e4ab"
RELEASE_NINJA="https://github.com/ninja-build/ninja/releases/download/v1.13.1/ninja-linux.zip"
RELEASE_NINJA_SHA256="0830252db77884957a1a4b87b05a1e2d9b5f658b8367f82999a941884cbe0238"

release_fetch() {
  local url=$1 sha=$2 dir=$3
  local file="$dir/${url##*/}"
  mkdir -p "$dir" || return 1
  if [ -f "$file" ] && echo "$sha  $file" | sha256sum -c --status; then
    printf '%s\n' "$file"
    return 0
  fi
  rm -f "$file"
  curl -fsSL --retry 3 -o "$file.part" "$url" || {
    echo "release_fetch: $url: download failed" >&2
    rm -f "$file.part"
    return 1
  }
  echo "$sha  $file.part" | sha256sum -c --status || {
    echo "release_fetch: $url: sha256 is not $sha" >&2
    rm -f "$file.part"
    return 1
  }
  mv "$file.part" "$file" || {
    echo "release_fetch: $file: cannot move the download into the cache" >&2
    rm -f "$file.part"
    return 1
  }
  printf '%s\n' "$file"
}

release_wheel_version() {
  local name=${1##*/}
  name=${name#*-}
  printf '%s\n' "${name%%-*}"
}

release_raft_release() {
  local year month patch
  IFS=. read -r year month patch < <(release_wheel_version "$RELEASE_WHEEL_LIBRAFT")
  printf '%02d.%02d.%02d\n' "$((10#$year))" "$((10#$month))" "$((10#$patch))"
}

release_want_raft() {
  local want
  want=$(release_raft_release)
  [ "$1" = "$want" ] || {
    echo "the installed raft reports RAFT $1, but RELEASE_WHEEL_LIBRAFT pins $want" >&2
    return 1
  }
}

release_racket_version() {
  local name=${1##*/}
  name=${name#racket-}
  printf '%s\n' "${name%%-*}"
}

release_words() {
  local -n words=$1
  shift
  read -ra words <<<"$*"
}

release_hand_back() {
  [ -z "$release_scratch" ] || rm -rf "$release_scratch"
  [ -z "${HOST_UID:-}" ] || [ ${#release_owned[@]} -eq 0 ] ||
    chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "${release_owned[@]}"
}

release_on_exit() {
  release_scratch=
  if [ "${1:-}" = --remove ]; then
    release_scratch=$2
    shift 2
  fi
  release_owned=("$@")
  trap release_hand_back EXIT
}

release_use_racket() {
  local cache=$1 dest=$2 installer
  installer=$(release_fetch "$RELEASE_RACKET" "$RELEASE_RACKET_SHA256" "$cache") || return 1
  sh "$installer" --in-place --dest "$dest" >/dev/null || {
    echo "release_use_racket: $installer did not install into $dest" >&2
    return 1
  }
  PATH="$dest/bin:$PATH"
}
