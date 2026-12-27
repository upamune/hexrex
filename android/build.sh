#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sdk=${ANDROID_HOME:-$HOME/Library/Android/sdk}
ndk=${ANDROID_NDK_HOME:-$sdk/ndk/27.1.12297006}
hex=${HEXAGON_SDK_ROOT:-$PWD/build/toolchain/6.7.0.0}
gen=${HEXREX_GEN:-build/gen}
if [[ -z ${HEXREX_GEN:-} && ! -d "$gen" && -d build/opt/gen ]]; then
    gen=build/opt/gen
fi
skel=${HEXREX_SKEL:-build/hexagon/libhexrex_dsp_skel.so}
if [[ ! -s "$skel" ]]; then
    echo "Missing $skel. Run 'make hexagon' or set HEXREX_SKEL to your v81 DSP library." >&2
    exit 1
fi
bt="$sdk/build-tools/36.0.0"
jar="$sdk/platforms/android-36/android.jar"
export JAVA_HOME=${JAVA_HOME:-$(dirname "$(dirname "$(command -v javac)")")}
out=build/chat
mkdir -p "$out"/{lib/arm64-v8a,assets}
lib="$out/lib/arm64-v8a/libhexrexchat.so"
if [[ ! -e "$lib" || ${SKIP_NATIVE:-0} != 1 ]]; then
    if [[ ! -f "$gen/hexrex_dsp_stub.c" || ! -f "$gen/hexrex_dsp.h" ]]; then
        echo "Generate the FastRPC stub first. See android/README.md or point HEXREX_GEN to the generated files." >&2
        exit 1
    fi
    "$ndk"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android35-clang \
        -shared -fPIC -Wl,-z,max-page-size=16384 -Wl,--no-undefined -std=c11 -O3 -march=armv8.7-a+dotprod+fp16 \
        -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations -pthread -DHEXREX_ENABLE_FASTRPC=1 \
        -DHEXREX_WITH_DFLASH2=1 -DHEXREX_APP=1 -I"$gen" -Iinclude -I"$hex/incs" -I"$hex/incs/stddef" \
        -I"$hex/ipc/fastrpc/rpcmem/inc" "$gen/hexrex_dsp_stub.c" android/entry.c \
        host/hexrex_{server,fastrpc,hxr,tokenizer,lfm3,dflash2,ufs,qwen4}.c \
        -L"$hex/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -lm -ldl -llog -landroid -o "$lib"
fi
cp "$skel" "$out/assets/libhexrex_dsp_skel.so"
tmp=$(mktemp -d "$out/compile.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/classes"
manifest=android/AndroidManifest.xml
tests=()
sources=(android/src/*.java)
preferences=conversation
if [[ ${TEST_APP:-0} == 1 ]]; then
    manifest="$tmp/AndroidManifest.xml"
    sed 's@</manifest>@<instrumentation android:name=".Smoke" android:targetPackage="com.upamune.hexrex"/></manifest>@' android/AndroidManifest.xml > "$manifest"
    tests=(android/tests/*.java)
    preferences=qa-conversation
fi
printf 'package com.upamune.hexrex; final class Storage { static final String NAME = "%s"; }\n' "$preferences" > "$tmp/Storage.java"
sources+=("$tmp/Storage.java")
"$bt/aapt2" compile --dir android/res -o "$tmp/res.zip"
"$bt/aapt2" link -I "$jar" -A "$out/assets" -o "$tmp/app.apk" --manifest "$manifest" --java "$tmp" "$tmp/res.zip"
javac -encoding UTF-8 --release 17 -classpath "$jar" -d "$tmp/classes" "$tmp/com/upamune/hexrex/R.java" "${sources[@]}" ${tests[@]+"${tests[@]}"}
"$bt/d8" --lib "$jar" --min-api 35 --output "$tmp" "$tmp"/classes/com/upamune/hexrex/*.class
(cd "$tmp" && zip -q app.apk classes.dex)
(cd "$out" && zip -q -0 "${tmp##*/}/app.apk" lib/arm64-v8a/libhexrexchat.so)
"$bt/zipalign" -P 16 -f 4 "$tmp/app.apk" "$tmp/aligned.apk"
ks="$HOME/.android/hexrex-local.jks"
if [[ ! -e "$ks" ]]; then
    mkdir -p "$HOME/.android"
    (umask 077; keytool -genkeypair -keystore "$ks" -alias hexrex -keyalg RSA -keysize 2048 -validity 10000 \
      -storepass android -keypass android -dname CN=HexrexLocal)
fi
"$bt/apksigner" sign --ks "$ks" --ks-pass pass:android --out "$out/Hexrex.apk" "$tmp/aligned.apk"
"$bt/apksigner" verify "$out/Hexrex.apk"
