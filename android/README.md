# Hexrex for Fold8

Open **Hexrex** and wait for the green dot beside the model name and **NPU**. Tap an example to edit it or write a message. Send with the arrow or Ctrl + Enter. The square stops generation. Tap the number below an answer to inspect decode speed including reasoning, visible answer speed, the last 32 answer tokens and the slowest 32-token window. The detail view also shows time spent waiting for Android to cool during generation. Input processing is timed separately.

Tap **Hexrex** and use **高温時に生成を一時停止** to control the app’s cooling pause. It defaults to on. When Android reports severe heat or higher, Hexrex waits before continuing input processing or generation. The switch takes effect at the next temperature check, including during a pause, and persists across restarts. Android’s own thermal limits remain in effect.

The top left button opens local conversations and drafts. The top right button creates a new conversation. Interrupted replies stay visible and are excluded from the next model input. The model has a combined 262,144-token context for formatted history, input, reasoning and answer.

The Android client binds a separate engine process. It streams responses over a Unix socket in the app's private directory. The app has no Internet permission and needs no ADB connection after provisioning. By default it uses full HX4 LFM3-1.7B with greedy DFlash2, adaptive trees up to 31 nodes and the Japanese draft vocabulary. The NPU indicator requires both target and draft CDSP sessions. Do not run a separate Hexrex server or benchmark concurrently.

## Build and install

This is a local development build for Android user 0 on the Fold8. It uses a debug signing key in `~/.android/hexrex-local.jks` and enables `run-as` to provision the model. Keep the key for upgrades. Uninstalling deletes the models and local conversations. The APK alone does not contain the models.

From the repository root, check the connected device and hardware as described in the [Fold8 instructions](../README.md#run-on-a-fold8). If the models are missing, use the fast variant to prepare them.

```sh
export HEXREX_MODEL_DIR="$PWD/build/fold8_models"
adb devices -l
./fold8.sh probe
uv run --with huggingface_hub ./fold8.sh --fast --adaptive-tree --download --bench-only
```

The installer checks the SHA-256 of each file and reuses matching copies from the existing Fold8 deployment. It needs these paths under `HEXREX_MODEL_DIR`.

- `hxr/lfm3-1.7b-hx4-full.hxr`
- `hxr/lfm3-dflash2-hx4.hxr`
- `LFM3-1.7B/tokenizer.json`

To compile the APK, use JDK 21, Android platform 36, SDK build tools 36.0.0, NDK 27.1.12297006 and Hexagon SDK 6.7.0.0. Set `ANDROID_HOME`, `ANDROID_NDK_HOME` and `HEXAGON_SDK_ROOT` if the defaults in `build.sh` differ. Generate the FastRPC bindings with the SDK's qaic on a supported host. If building on a different machine, copy the generated directory and point `HEXREX_GEN` to it.

```sh
make hexagon build/gen/hexrex_dsp_stub.c
android/build.sh
android/install.sh
```

The build embeds `build/hexagon/libhexrex_dsp_skel.so` and uses the bindings in `build/gen/`. For a separate v81 build, set `HEXREX_SKEL` to its shared library. The output is `build/chat/Hexrex.apk`. Use `SKIP_NATIVE=1` only when the host native sources, generated bindings and NDK flags have not changed.

## Choose the target

The default installer selects full HX4. To try [calibrated W4A8](../docs/W4A8.md), prepare `hxr/lfm3-1.7b-w4a8.hxr` under the same model directory, build the APK and run `android/install.sh --w4a8`. The installer switches the target after checking all three files. It keeps the other target in private storage. Run `android/install.sh` to select full HX4 again. With both models installed, tap the title while idle to switch using **W4A8 を試す** or **HX4 に戻す**. The status line shows which model the server loaded. Switching restarts the engine and keeps the conversation. W4A8 can change both the wording and the length of replies.

## Device checks

The test APK uses separate chat preferences. The first check binds the engine and exercises a two-turn Japanese conversation through EOS. The second tests the UI, generation meter, cancellation, history, draft restoration and switching in both directions when both models are present. Each successful check ends with `INSTRUMENTATION_CODE: -1`. Reinstall the normal build after testing.

```sh
TEST_APP=1 android/build.sh
android/install.sh
adb shell am instrument --user 0 -w com.upamune.hexrex/.Smoke
adb shell am instrument --user 0 -e ui true -w com.upamune.hexrex/.Smoke
android/build.sh
android/install.sh
```
