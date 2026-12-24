#include <jni.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

extern int main(int, char **);

/* Only called in the dedicated :engine process. FastRPC searches this
 * directory for the v81 skeleton and per-process timeout configuration. */
JNIEXPORT jint JNICALL Java_com_upamune_hexrex_Engine_serve(JNIEnv *env, jclass cls, jstring home) {
    const char *root = (*env)->GetStringUTFChars(env, home, NULL);
    if (!root) return 1;
    char path[256];
    snprintf(path, sizeof(path), "%s/chat.sock", root);
    int rc = chdir(root);
    (*env)->ReleaseStringUTFChars(env, home, root);
    if (rc) return 1;
    if (!freopen("engine.log", "w", stderr)) return 1;
    setvbuf(stderr, NULL, _IONBF, 0);
    char *args[] = {"hexrex",
                    "--model",
                    access("w4a8.enabled", F_OK) == 0 ? "lfm3-1.7b-w4a8.hxr" : "lfm3-1.7b-hx4-full.hxr",
                    "--draft",
                    "lfm3-dflash2-hx4.hxr",
                    "--tokenizer",
                    "tokenizer.json",
                    "--tree-nodes",
                    "31",
                    "--adaptive-tree",
                    "--ja-draft",
                    "--host",
                    path,
                    NULL};
    return main((int)(sizeof(args) / sizeof(args[0])) - 1, args);
}
