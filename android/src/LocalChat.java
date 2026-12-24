package com.upamune.hexrex;

import android.net.LocalSocket;
import android.net.LocalSocketAddress;
import java.io.*;
import java.nio.charset.StandardCharsets;
import org.json.*;

final class LocalChat {
    private final File socket;
    private volatile LocalSocket active;
    private volatile boolean cancelled;
    interface Sink { void onEvent(JSONObject event) throws Exception; }

    LocalChat(File root) { socket = new File(root, "chat.sock"); }

    boolean wasCancelled() { return cancelled; }

    void cancel() {
        cancelled = true;
        LocalSocket s = active;
        if (s != null) {
            try { s.shutdownInput(); } catch (IOException ignored) {}
            try { s.close(); } catch (IOException ignored) {}
        }
    }

    JSONObject health() throws Exception { return request("/health", null, null); }

    void send(JSONArray messages, Sink sink) throws Exception {
        JSONObject payload = new JSONObject().put("messages", messages).put("temperature", 0)
                .put("stream", true).put("max_tokens", 262144);
        request("/v1/chat/completions?metrics=1", payload, sink);
    }

    private JSONObject request(String path, JSONObject body, Sink sink) throws Exception {
        try (LocalSocket s = new LocalSocket()) {
            active = s;
            if (cancelled) throw new InterruptedIOException();
            s.connect(new LocalSocketAddress(socket.getPath(), LocalSocketAddress.Namespace.FILESYSTEM));
            s.setSoTimeout(body == null ? 3000 : 900000);
            byte[] data = body == null ? new byte[0] : body.toString().getBytes(StandardCharsets.UTF_8);
            String header = (body == null ? "GET " : "POST ") + path +
                    " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: " +
                    data.length + "\r\nConnection: close\r\n\r\n";
            OutputStream out = s.getOutputStream();
            out.write(header.getBytes(StandardCharsets.US_ASCII));
            out.write(data);
            out.flush();
            BufferedReader in = new BufferedReader(new InputStreamReader(s.getInputStream(), StandardCharsets.UTF_8));
            String first = in.readLine();
            if (first == null) throw new EOFException();
            String line;
            while ((line = in.readLine()) != null && !line.isEmpty()) {}
            if (!first.contains(" 200 ")) throw new IOException(first + " " + in.readLine());
            if (sink == null) return new JSONObject(in.readLine());
            while (!cancelled && (line = in.readLine()) != null) {
                if (!line.startsWith("data: ")) continue;
                if (line.equals("data: [DONE]")) return null;
                sink.onEvent(new JSONObject(line.substring(6)));
            }
            throw new EOFException();
        } finally { active = null; }
    }
}
