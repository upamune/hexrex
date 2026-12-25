package com.upamune.hexrex;

import android.app.*;
import android.content.*;
import android.content.res.Configuration;
import android.graphics.*;
import android.os.*;
import android.text.*;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import java.io.*;
import java.text.DateFormat;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;
import static com.upamune.hexrex.Design.FULL;
import static com.upamune.hexrex.Design.WRAP;

public final class Chat extends Activity {
    private Design ui;
    private LinearLayout screen, feed, composer;
    private FrameLayout root;
    private ScrollView scroller;
    private EditText input;
    private Design.Glyph send, dot;
    private TextView subtitle;
    private View menu, create;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private SharedPreferences prefs;
    private Conversation chat;
    private LocalChat request;
    private boolean bound, ready, failed, visible;
    private boolean w4a8;
    private IBinder engine;
    private int attempt;
    private final Runnable saveDraft = () -> chat.save(prefs);
    private final Runnable release = this::releaseEngine;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        prefs = getSharedPreferences(Storage.NAME, MODE_PRIVATE);
        String active = prefs.getString("active", "");
        chat = new Conversation();
        for (Conversation c : Conversation.load(prefs)) if (c.key.equals(active)) chat = c;
        ui = new Design(this);
        root = new FrameLayout(this);
        root.setBackgroundColor(ui.paper);
        screen = ui.stack(true);
        root.addView(screen, new FrameLayout.LayoutParams(FULL, FULL, Gravity.CENTER_HORIZONTAL));
        root.setOnApplyWindowInsetsListener((v,insets) -> {
            Insets in = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout()
                    | WindowInsets.Type.ime());
            boolean follow = atBottom();
            v.setPadding(in.left, in.top, in.right, in.bottom);
            if (follow) toBottom();
            return insets;
        });
        root.addOnLayoutChangeListener((v,l,t,r,b,ol,ot,or,ob) -> {
            int w = Math.min(ui.dp(720), r-l-v.getPaddingLeft()-v.getPaddingRight());
            if (w > 0 && screen.getLayoutParams().width != w) {
                ViewGroup.LayoutParams p = screen.getLayoutParams();
                p.width = w;
                screen.setLayoutParams(p);
            }
        });
        setContentView(root);
        int light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS |
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
        getWindow().getInsetsController().setSystemBarsAppearance(ui.dark ? 0 : light, light);
        header();
        scroller = new ScrollView(this);
        scroller.setFillViewport(true);
        scroller.setVerticalScrollBarEnabled(false);
        feed = ui.stack(true);
        feed.setPadding(ui.dp(20), ui.dp(8), ui.dp(20), ui.dp(8));
        scroller.addView(feed, new ScrollView.LayoutParams(FULL, WRAP));
        screen.addView(scroller, ui.grow(FULL, 0));
        editor();
        renderChat();
    }

    private void header() {
        LinearLayout bar = ui.stack(false);
        bar.setPadding(ui.dp(8), ui.dp(4), ui.dp(8), ui.dp(4));
        menu = ui.action("menu", "会話履歴", v -> history());
        bar.addView(menu, ui.box(48,48));
        LinearLayout title = ui.stack(true);
        TextView brand = ui.label("Hexrex", 20, ui.ink, true);
        brand.setTypeface(Typeface.create("sans-serif", Typeface.BOLD));
        brand.setLetterSpacing(-.035f);
        title.addView(brand,ui.box(WRAP,WRAP));
        LinearLayout status = ui.stack(false);
        dot = ui.new Glyph("dot", ui.subtle, 8);
        status.addView(dot, ui.box(14,16));
        subtitle = ui.label("準備中", 11, ui.subtle, true);
        status.addView(subtitle);
        title.addView(status,ui.box(WRAP,WRAP));
        title.setGravity(Gravity.CENTER);
        title.setOnClickListener(v -> {
            if (failed) { releaseEngine(); connect(); }
            else info();
        });
        bar.addView(title, ui.grow(0, 52));
        create = ui.action("new", "新しい会話", v -> open(new Conversation()));
        bar.addView(create, ui.box(48,48));
        screen.addView(bar, ui.box(FULL, WRAP));
    }

    private void editor() {
        composer = ui.stack(false);
        composer.setBackground(ui.surface(ui.card, 28, ui.border));
        composer.setPadding(ui.dp(18), ui.dp(5), ui.dp(5), ui.dp(5));
        composer.setElevation(ui.dp(2));
        input = new EditText(this);
        input.setBackground(null);
        input.setPadding(0,ui.dp(8),ui.dp(6),ui.dp(8));
        input.setTextSize(16);
        input.setTextColor(ui.ink);
        input.setHintTextColor(ui.subtle);
        input.setHint("メッセージを入力");
        input.setMaxLines(6);
        input.setMinHeight(ui.dp(46));
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE |
                InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        input.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_EXTRACT_UI);
        input.setOnKeyListener((v,key,e) -> {
            if (key != KeyEvent.KEYCODE_ENTER || !e.isCtrlPressed()) return false;
            if (e.getAction() == KeyEvent.ACTION_DOWN && request == null) submit();
            return true;
        });
        input.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence text, int start, int n, int after) {}
            public void onTextChanged(CharSequence text, int start, int before, int count) {}
            public void afterTextChanged(Editable text) {
                chat.draft = text.toString();
                controls();
                main.removeCallbacks(saveDraft);
                main.postDelayed(saveDraft, 350);
            }
        });
        composer.addView(input, ui.grow(0, WRAP));
        send = ui.new Glyph("arrow", ui.onAccent, 23);
        send.setOnClickListener(v -> {
            if (request != null) request.cancel();
            else if (failed) { releaseEngine(); connect(); }
            else submit();
        });
        LinearLayout.LayoutParams p = ui.box(46,46);
        p.gravity = Gravity.BOTTOM;
        composer.addView(send, p);
        LinearLayout.LayoutParams box = ui.box(FULL, WRAP);
        box.setMargins(ui.dp(15),ui.dp(8),ui.dp(15),ui.dp(2));
        screen.addView(composer, box);
        LinearLayout foot = ui.stack(false);
        foot.setGravity(Gravity.CENTER);
        foot.addView(ui.new Glyph("lock", ui.subtle, 13), ui.box(21,20));
        foot.addView(ui.label("会話はこの端末内だけに保存されます", 11, ui.subtle, false));
        screen.addView(foot, ui.box(FULL,34));
    }

    private void controls() {
        boolean busy = request != null;
        boolean enabled = busy || failed || (ready && !chat.draft.trim().isEmpty());
        send.icon = busy ? "stop" : "arrow";
        send.color = enabled ? ui.onAccent : ui.subtle;
        send.setContentDescription(busy ? "生成を停止" : failed ? "再接続" : "送信");
        if (send.isEnabled() != enabled || send.getBackground() == null)
            ui.touch(send, enabled ? ui.accent : ui.tint, 24);
        send.setEnabled(enabled);
        send.invalidate();
        for (View b : new View[]{menu,create}) {
            b.setEnabled(!busy);
            b.setAlpha(busy ? .36f : 1f);
        }
        subtitle.setText(failed ? "接続できません・再試行" : ready ? "LFM3 1.7B  ·  " + (w4a8 ? "W4A8" : "HX4") + "  ·  NPU" : "モデルを準備中");
        dot.color = ready ? (ui.dark ? 0xff7ae9aa : 0xff179861) : failed ? 0xffcc6134 : ui.subtle;
        dot.invalidate();
    }

    private void welcome() {
        LinearLayout hero = ui.stack(true);
        hero.setGravity(Gravity.CENTER);
        hero.setPadding(0,ui.dp(24),0,ui.dp(28));
        ImageView logo = ui.mark(21);
        logo.setScaleType(ImageView.ScaleType.CENTER_CROP);
        hero.addView(logo, ui.box(74,74));
        TextView greeting = ui.label("今日は、何を話す？", 25, ui.ink, true);
        greeting.setTypeface(Typeface.DEFAULT_BOLD);
        greeting.setLetterSpacing(-.035f);
        greeting.setPadding(0, ui.dp(22),0,ui.dp(8));
        hero.addView(greeting,ui.box(WRAP,WRAP));
        hero.addView(ui.label("オフラインで、いつでも気軽に。",14,ui.subtle,false),ui.box(WRAP,WRAP));
        feed.addView(hero, ui.grow(FULL,WRAP));
        LinearLayout ideas = ui.stack(true);
        String[][] prompts = {
            {"leaf", "週末の過ごし方を考える", "週末に家でできる気分転換を、3つ教えて。"},
            {"mail", "仕事のメールを整える", "「少し遅れます」を仕事相手に送る短いメールにして。"},
            {"sun", "空が青く見えるのはなぜ？", "空が青く見えるのはどうして？小学生向けに教えて。"}
        };
        for (String[] item : prompts) {
            LinearLayout line = ui.stack(false);
            line.setPadding(ui.dp(14),ui.dp(7),ui.dp(14),ui.dp(7));
            line.setMinimumHeight(ui.dp(56));
            ui.touch(line, ui.card, 17);
            line.addView(ui.new Glyph(item[0],ui.accent,21), ui.box(26,32));
            TextView txt = ui.label(item[1],14,ui.ink,true);
            txt.setPadding(ui.dp(10),0,ui.dp(5),0);
            line.addView(txt,ui.grow(0,WRAP));
            line.addView(ui.new Glyph("insert",ui.subtle,17),ui.box(20,26));
            line.setOnClickListener(v -> {
                input.setText(item[2]);
                input.setSelection(input.length());
                input.requestFocus();
                getSystemService(InputMethodManager.class).showSoftInput(input,0);
            });
            LinearLayout.LayoutParams p = ui.box(FULL,WRAP);
            p.bottomMargin=ui.dp(9);
            ideas.addView(line,p);
        }
        feed.addView(ideas,ui.box(getResources().getConfiguration().screenWidthDp > 520 ? 440 : FULL,WRAP));
    }

    private void renderChat() {
        feed.removeAllViews();
        input.setText(chat.draft);
        input.setSelection(input.length());
        if (chat.turns.isEmpty()) welcome();
        else for (Conversation.Turn t : chat.turns) new Reply(t).finish(null);
        controls();
        toBottom();
    }
    private boolean atBottom() {
        return feed == null || feed.getHeight() - scroller.getHeight() - scroller.getScrollY() < ui.dp(62);
    }
    private void toBottom() {
        if (scroller != null) scroller.post(() -> scroller.scrollTo(0, Math.max(0, feed.getHeight()-scroller.getHeight())));
    }
    private void open(Conversation next) {
        if (request != null) return;
        main.removeCallbacks(saveDraft);
        chat.save(prefs);
        chat = next;
        chat.save(prefs);
        renderChat();
    }

    private static String rate(double n) {
        return n > 0 ? String.format(Locale.US,"%.1f tok/s",n) : "—";
    }

    private final class Reply {
        final Conversation.Turn turn;
        final TextView body, speed;
        final View copy;
        Reply(Conversation.Turn turn) {
            this.turn = turn;
            TextView prompt = ui.label(turn.prompt,16,ui.ink,false);
            prompt.setPadding(ui.dp(16),ui.dp(11),ui.dp(16),ui.dp(11));
            prompt.setLineSpacing(ui.dp(5),1);
            prompt.setMaxWidth(Math.min(ui.dp(540), getResources().getDisplayMetrics().widthPixels-ui.dp(74)));
            prompt.setBackground(ui.surface(ui.tint,21,0));
            prompt.setTextIsSelectable(true);
            LinearLayout.LayoutParams mine = ui.box(WRAP,WRAP);
            mine.gravity = Gravity.END;
            mine.setMargins(ui.dp(20),ui.dp(12),0,ui.dp(21));
            feed.addView(prompt,mine);
            LinearLayout row = ui.stack(false);
            row.addView(ui.mark(8),ui.box(28,28));
            TextView name = ui.label("Hexrex",15,ui.ink,true);
            name.setPadding(ui.dp(9),0,0,0);
            row.addView(name,ui.grow(0,WRAP));
            feed.addView(row,ui.box(FULL,WRAP));
            body = ui.label("",16,ui.ink,false);
            body.setPadding(0,ui.dp(12),0,0);
            body.setLineSpacing(ui.dp(7),1.04f);
            body.setVisibility(View.GONE);
            feed.addView(body,ui.box(FULL,WRAP));
            LinearLayout actions = ui.stack(false);
            speed = ui.label("入力を処理中…",13,ui.subtle,true);
            speed.setTypeface(Typeface.create("sans-serif",Typeface.NORMAL));
            speed.setFontFeatureSettings("tnum");
            actions.addView(speed,ui.grow(0,WRAP));
            copy = ui.action("copy","回答をコピー",v ->
                    getSystemService(android.content.ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("Hexrex",turn.answer)));
            copy.setVisibility(View.INVISIBLE);
            actions.addView(copy,ui.box(48,48));
            feed.addView(actions,ui.box(FULL,WRAP));
        }
        void append(String text, String state) {
            boolean follow = atBottom();
            if (!text.isEmpty()) {
                body.setVisibility(View.VISIBLE);
                body.append(text);
            }
            speed.setText(state);
            if (follow) toBottom();
        }
        void finish(String error) {
            boolean follow = atBottom();
            boolean empty = turn.answer.isBlank();
            if (!empty) {
                body.setVisibility(View.VISIBLE);
                body.setText(MessageText.render(turn.answer));
                body.setTextIsSelectable(true);
                copy.setVisibility(View.VISIBLE);
            }
            speed.setMinHeight(ui.dp(48));
            if (turn.complete && turn.metrics != null) {
                JSONObject m = turn.metrics;
                speed.setText(rate(m.optDouble("decode_tok_s")) + "  ·  " + m.optInt("completion_tokens") + " tokens  ›");
                speed.setOnClickListener(v -> details(m));
            } else {
                speed.setText((error == null ? "中断しました" : error) + "  ·  再入力");
                speed.setTextColor(ui.accent);
                speed.setOnClickListener(v -> {
                    if (input.length() == 0) {
                        input.setText(turn.prompt);
                        input.setSelection(input.length());
                        input.requestFocus();
                    }
                });
            }
            if (follow) toBottom();
        }
    }

    private void submit() {
        String prompt = input.getText().toString().trim();
        if (!ready || request != null || prompt.isEmpty()) return;
        final JSONArray messages;
        try { messages = chat.messages(prompt); } catch (JSONException e) { return; }
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(input.getWindowToken(),0);
        input.clearFocus();
        if (chat.turns.isEmpty()) feed.removeAllViews();
        Conversation.Turn turn = new Conversation.Turn(prompt);
        chat.turns.add(turn);
        chat.updated = System.currentTimeMillis();
        Reply reply = new Reply(turn);
        LocalChat link = new LocalChat(getFilesDir());
        request = link;
        input.setText("");
        chat.save(prefs);
        controls();
        toBottom();
        io.execute(() -> {
            Stream stream = new Stream(reply,link);
            String error = null;
            try {
                link.send(messages,stream);
                if (!stream.done) error = "生成上限に達しました";
            } catch (Exception ex) {
                if (!link.wasCancelled()) error = ex.getMessage() != null && ex.getMessage().contains("Prompt too long")
                        ? "会話が長すぎます" : "生成に失敗しました";
            }
            final String problem = error;
            main.post(() -> {
                if (request != link || isDestroyed()) return;
                request = null;
                turn.answer = stream.answer.toString();
                turn.complete = problem == null && stream.done && !turn.answer.isBlank();
                turn.metrics = stream.metrics;
                reply.finish(problem);
                chat.save(prefs);
                controls();
                if (!visible) main.postDelayed(release,30000);
            });
        });
    }

    private final class Stream implements LocalChat.Sink {
        final Reply reply;
        final LocalChat link;
        final StringBuilder answer = new StringBuilder();
        JSONObject metrics;
        boolean done;
        int posted;
        long last;
        String progress="";
        Stream(Reply r,LocalChat l) { reply=r; link=l; }
        @Override public void onEvent(JSONObject event) throws Exception {
            if (event.has("error")) throw new IOException("Inference failed");
            JSONObject prep = event.optJSONObject("hexrex_prefill");
            if (prep != null) {
                String message = prep.optBoolean("cooling") ? "冷却後に自動で再開します" + progress : "入力を処理中…";
                main.post(() -> { if (request == link) reply.speed.setText(message); });
                return;
            }
            JSONObject choice = event.getJSONArray("choices").getJSONObject(0);
            answer.append(choice.getJSONObject("delta").optString("content",""));
            JSONObject live = event.optJSONObject("hexrex_progress");
            if (live != null) progress = "  ·  " + rate(live.optDouble("decode_tok_s"));
            if (event.has("hexrex_metrics")) {
                metrics = event.getJSONObject("hexrex_metrics");
                done = "stop".equals(choice.optString("finish_reason"));
            }
            long now = SystemClock.uptimeMillis();
            if (now-last < 70 && metrics == null) return;
            String part = answer.substring(posted);
            posted = answer.length();
            String state = (posted == 0 ? "考え中" : "生成中") + progress;
            main.post(() -> { if (request == link) reply.append(part,state); });
            last = now;
        }
    }

    private AlertDialog.Builder dialog(String title) {
        return new AlertDialog.Builder(this,ui.dark ? android.R.style.Theme_Material_Dialog_Alert
                : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle(title);
    }
    AlertDialog info() {
        String target = "LFM3 1.7B" + (ready ? (w4a8 ? "  ·  W4A8（試験版）" : "  ·  HX4") : "");
        ScrollView scroll = new ScrollView(this);
        LinearLayout panel = ui.stack(true);
        panel.setPadding(ui.dp(24),ui.dp(12),ui.dp(24),ui.dp(12));
        scroll.addView(panel);
        panel.addView(ui.label(target + "\nDFlash2  ·  Hexagon v81",15,ui.ink,true),ui.box(FULL,WRAP));
        File disabled = new File(getFilesDir(),"thermal-pause.disabled");
        Switch pause = new Switch(this);
        pause.setText("高温時に生成を一時停止");
        pause.setTextSize(15);
        pause.setTextColor(ui.ink);
        pause.setSwitchPadding(ui.dp(10));
        pause.setMinHeight(ui.dp(52));
        pause.setChecked(!disabled.exists());
        pause.setOnCheckedChangeListener((button,enabled) -> {
            try {
                if (enabled) {
                    if (disabled.exists() && !disabled.delete()) throw new IOException();
                } else disabled.createNewFile();
            } catch (IOException e) {
                button.setChecked(!disabled.exists());
                Toast.makeText(this,"冷却の設定を保存できませんでした",Toast.LENGTH_SHORT).show();
            }
        });
        panel.addView(pause,ui.box(FULL,WRAP));
        panel.addView(ui.label("オンにすると、端末が冷めるまで入力処理と生成を待ちます。オフでもAndroidの温度保護は働きます。",13,ui.subtle,false),ui.box(FULL,WRAP));
        TextView help = ui.label("会話の入力と出力を合わせて最大262,144トークンです。回答の下の速度をタップすると、本文の生成速度も確認できます。",13,ui.subtle,false);
        help.setPadding(0,ui.dp(16),0,0);
        panel.addView(help,ui.box(FULL,WRAP));
        AlertDialog.Builder box = dialog("Hexrex").setView(scroll).setPositiveButton("閉じる",null);
        File other = new File(getFilesDir(),w4a8 ? "lfm3-1.7b-hx4-full.hxr" : "lfm3-1.7b-w4a8.hxr");
        if (ready && request == null && other.isFile())
            box.setNeutralButton(w4a8 ? "HX4 に戻す" : "W4A8 を試す",(d,i) -> switchTarget());
        return box.show();
    }
    private void switchTarget() {
        if (request != null || !ready || engine == null) return;
        File flag = new File(getFilesDir(),"w4a8.enabled");
        try {
            if (w4a8) {
                if (flag.exists() && !flag.delete()) throw new IOException();
            } else flag.createNewFile();
        } catch (IOException e) {
            Toast.makeText(this,"モデルの設定を保存できませんでした",Toast.LENGTH_SHORT).show();
            return;
        }
        // Engine exits when the last client unbinds. Wait for the old
        // socket owner to exit before starting the next model.
        IBinder old = engine;
        releaseEngine();
        int current = attempt;
        io.execute(() -> {
            for (int i=0;i<100 && old.isBinderAlive();i++) SystemClock.sleep(20);
            main.post(() -> { if (current == attempt && !isFinishing() && !isDestroyed()) connect(); });
        });
    }
    private void details(JSONObject m) {
        dialog("生成の詳細").setMessage("生成全体　" + rate(m.optDouble("decode_tok_s"))
                + "\n回答本文　" + rate(m.optDouble("answer_tok_s"))
                + "\n末尾32トークン　" + rate(m.optDouble("answer_tail32_tok_s"))
                + "\n最も遅い32トークン　" + rate(m.optDouble("answer_min32_tok_s"))
                + (m.optDouble("decode_cooling_s",0)>0
                        ? String.format(Locale.US,"\n生成中の冷却待ち　%.1f 秒",m.optDouble("decode_cooling_s")) : "")
                + "\n\n入力　" + m.optInt("prompt_tokens") + " トークン"
                + "\n生成　" + m.optInt("completion_tokens") + " トークン"
                + "\n本文　" + m.optInt("answer_tokens") + " トークン"
                + "\n\n生成全体には思考中のトークンも含みます。入力の処理時間は含みません。")
                .setPositiveButton("閉じる",null).show();
    }
    private void history() {
        chat.save(prefs);
        ArrayList<Conversation> records = Conversation.load(prefs);
        ScrollView list = new ScrollView(this);
        LinearLayout col = ui.stack(true);
        list.addView(col);
        AlertDialog dlg = dialog("会話履歴").setView(list).setPositiveButton("閉じる",null).create();
        if (records.isEmpty()) {
            TextView empty = ui.label("まだ会話がありません",15,ui.subtle,false);
            empty.setPadding(0,ui.dp(28),0,ui.dp(20));
            col.addView(empty);
        }
        for (Conversation c : records) {
            LinearLayout row = ui.stack(false);
            row.setPadding(ui.dp(14),ui.dp(4),ui.dp(8),ui.dp(4));
            LinearLayout meta = ui.stack(true);
            ui.touch(meta,c.key.equals(chat.key)?ui.tint:Color.TRANSPARENT,14);
            meta.setPadding(ui.dp(12),ui.dp(10),ui.dp(8),ui.dp(10));
            TextView title = ui.label(c.title(),15,ui.ink,true);
            title.setSingleLine();
            title.setEllipsize(TextUtils.TruncateAt.END);
            meta.addView(title,ui.box(FULL,WRAP));
            String when = DateFormat.getDateTimeInstance(DateFormat.SHORT,DateFormat.SHORT).format(new Date(c.updated));
            meta.addView(ui.label(when + (c.draft.isEmpty()?"":"  ·  下書き"),12,ui.subtle,false),ui.box(FULL,WRAP));
            meta.setOnClickListener(v -> { dlg.dismiss(); open(c); });
            row.addView(meta,ui.grow(0,WRAP));
            row.addView(ui.action("trash","会話を削除", v ->
                    dialog("この会話を削除しますか？").setNegativeButton("キャンセル",null)
                        .setPositiveButton("削除",(a,b) -> {
                            if (c.key.equals(chat.key)) open(new Conversation());
                            prefs.edit().remove(c.key).apply();
                            dlg.dismiss();
                        }).show()),ui.box(48,48));
            col.addView(row,ui.box(FULL,WRAP));
        }
        dlg.show();
    }

    private final ServiceConnection connection = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName n,IBinder b) {
            engine = b;
            int current = ++attempt;
            io.execute(() -> {
                for (int i=0;i<80;i++) {
                    try {
                        JSONObject h = new LocalChat(getFilesDir()).health();
                        boolean active = h.optBoolean("cdsp") && h.optBoolean("draft_cdsp");
                        main.post(() -> {
                            if (current != attempt) return;
                            w4a8 = h.optString("model").endsWith("-w4a8");
                            ready=active;
                            failed=!active;
                            controls();
                        });
                        return;
                    } catch(Exception e) { SystemClock.sleep(200); }
                }
                main.post(() -> { if (current == attempt) { failed=true; controls(); } });
            });
        }
        @Override public void onServiceDisconnected(ComponentName n) {
            attempt++;
            ready=false;
            failed=true;
            controls();
        }
    };
    private void connect() {
        if (bound) return;
        failed=false;
        ready=false;
        bound=bindService(new Intent(this,Engine.class),connection,BIND_AUTO_CREATE);
        failed=!bound;
        controls();
    }
    private void releaseEngine() {
        if (request != null) return;
        attempt++;
        if (bound) unbindService(connection);
        engine=null;
        ready=bound=false;
        controls();
    }
    @Override protected void onStart() {
        super.onStart();
        visible=true;
        main.removeCallbacks(release);
        connect();
    }
    @Override protected void onStop() {
        visible=false;
        chat.save(prefs);
        main.postDelayed(release,30000);
        super.onStop();
    }
    @Override protected void onDestroy() {
        if (request != null) request.cancel();
        request=null;
        chat.save(prefs);
        main.removeCallbacksAndMessages(null);
        releaseEngine();
        io.shutdownNow();
        super.onDestroy();
    }
    @Override public void onConfigurationChanged(Configuration config) {
        super.onConfigurationChanged(config);
        if (ui.dark != ((config.uiMode & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES)
                && request == null) recreate();
        else if (request == null) renderChat();
        root.requestApplyInsets();
    }
}
