#!/bin/bash
# Builds the engine that runs the chat helper on the phone: llama.cpp (MIT licence), from its published source.
#   android/build_helper.sh <folder of the Android NDK> [arm64-v8a x86_64]
# The results go into android/app/src/main/jniLibs, which is not in the repo. Without them the app works, minus the helper.
set -euo pipefail
ndk=$1; shift
abis=${*:-arm64-v8a x86_64}
version=v1.3.0
sha=dd8df5a3c2ce85d42f6a5fbaedfaac9211916fa39c1ed5b2ddf34bbc6b1f097c
here=$(cd "$(dirname "$0")" && pwd)
work=${HELPER_WORK:-$here/build/helper}
mkdir -p "$work"
if [ ! -d "$work/src" ]; then
    curl -sSfL --retry 3 -o "$work/src.tgz" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$version.tar.gz"
    echo "$sha  $work/src.tgz" | sha256sum -c -
    mkdir "$work/src.new" && tar xzf "$work/src.tgz" -C "$work/src.new" --strip-components=1 && mv "$work/src.new" "$work/src"
fi
for abi in $abis; do
    if [ "$abi" = x86_64 ]; then  # the emulator, for testing
        cpu="-DGGML_SSE42=ON -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF"
    else  # one library per kind of processor; the right one is picked on the phone
        cpu="-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON"
    fi
    cmake -S "$work/src" -B "$work/$abi" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-28 \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_OPENSSL=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
        -DGGML_NATIVE=OFF $cpu > "$work/$abi.log"
    ninja -C "$work/$abi" llama-server >> "$work/$abi.log" || { tail -40 "$work/$abi.log"; exit 1; }
    out="$here/app/src/main/jniLibs/$abi"
    rm -rf "$out" && mkdir -p "$out"
    cp -L "$work/$abi"/bin/*.so "$out/"
    cp "$work/$abi/bin/llama-server" "$out/libllama-server.so"  # Android only unpacks files named like this
    "$ndk"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$out"/*.so
done
mkdir -p "$here/app/src/main/assets" && cp "$work/src/LICENSE" "$here/app/src/main/assets/llama.cpp-LICENSE.txt"
