package com.upamune.hexrex;

import android.content.SharedPreferences;
import org.json.*;
import java.util.*;

final class Conversation {
    final String key;
    long updated;
    String draft;
    final ArrayList<Turn> turns = new ArrayList<>();

    static final class Turn {
        final String prompt;
        String answer = "";
        JSONObject metrics;
        boolean complete;
        Turn(String prompt) { this.prompt = prompt; }
    }

    Conversation() {
        key = "chat." + UUID.randomUUID();
        updated = System.currentTimeMillis();
        draft = "";
    }

    Conversation(String key, JSONObject json) throws JSONException {
        this.key = key;
        updated = json.getLong("updated");
        draft = json.optString("draft", "");
        JSONArray list = json.getJSONArray("turns");
        for (int i = 0; i < list.length(); i++) {
            JSONObject row = list.getJSONObject(i);
            Turn t = new Turn(row.getString("prompt"));
            t.answer = row.getString("answer");
            t.metrics = row.optJSONObject("metrics");
            t.complete = row.optBoolean("complete");
            turns.add(t);
        }
    }

    String title() { return turns.isEmpty() ? draft : turns.get(0).prompt; }

    void save(SharedPreferences prefs) {
        SharedPreferences.Editor edit = prefs.edit().putString("active", key);
        if (turns.isEmpty() && draft.trim().isEmpty()) {
            edit.remove(key).apply();
            return;
        }
        try {
            JSONArray list = new JSONArray();
            for (Turn t : turns)
                list.put(new JSONObject().put("prompt", t.prompt).put("answer", t.answer)
                        .put("metrics", t.metrics).put("complete", t.complete));
            JSONObject data = new JSONObject().put("draft", draft).put("turns", list).put("updated", updated);
            edit.putString(key, data.toString()).apply();
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
    }

    static ArrayList<Conversation> load(SharedPreferences prefs) {
        ArrayList<Conversation> chats = new ArrayList<>();
        for (Map.Entry<String, ?> item : prefs.getAll().entrySet()) {
            if (!item.getKey().startsWith("chat.")) continue;
            try {
                chats.add(new Conversation(item.getKey(), new JSONObject(item.getValue().toString())));
            } catch (JSONException ignored) {
                // A damaged record must not prevent access to other conversations.
            }
        }
        chats.sort((a,b) -> Long.compare(b.updated, a.updated));
        return chats;
    }

    JSONArray messages(String prompt) throws JSONException {
        JSONArray result = new JSONArray();
        for (Turn t : turns) {
            if (!t.complete) continue;
            result.put(new JSONObject().put("role", "user").put("content", t.prompt));
            result.put(new JSONObject().put("role", "assistant").put("content", t.answer));
        }
        return result.put(new JSONObject().put("role", "user").put("content", prompt));
    }
}
