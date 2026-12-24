package com.upamune.hexrex;

import android.app.Service;
import android.content.Intent;
import android.os.Binder;
import android.os.IBinder;
import android.os.Process;
import android.util.Log;
import java.io.*;

public final class Engine extends Service {
    private static native int serve(String directory);
    private final Binder binder = new Binder();

    @Override public IBinder onBind(Intent intent) { return binder; }

    @Override public void onCreate() {
        super.onCreate();
        new Thread(null, () -> {
            try {
                File root = getFilesDir();
                try (InputStream in = getAssets().open("libhexrex_dsp_skel.so");
                     OutputStream out = new FileOutputStream(new File(root, "libhexrex_dsp_skel.so"))) {
                    in.transferTo(out);
                }
                String configName = getPackageName() + ":engine.debugconfig";
                try (FileWriter config = new FileWriter(new File(root, configName))) {
                    config.write("rpctimeout=3600000\n");
                }
                android.system.Os.setenv("ADSP_LIBRARY_PATH",
                        root + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp", true);
                System.loadLibrary("hexrexchat");
                Log.e("Hexrex", "Engine exited with status " + serve(root.getPath()));
            } catch (Exception | LinkageError e) {
                Log.e("Hexrex", "Cannot load engine", e);
            }
        }, "Hexrex", 8L << 20).start();
    }

    @Override public void onDestroy() {
        super.onDestroy();
        Process.killProcess(Process.myPid());
    }
}
