package com.upamune.hexrex;

import android.content.*;
import android.content.res.*;
import android.graphics.*;
import android.graphics.drawable.*;
import android.util.TypedValue;
import android.view.*;
import android.widget.*;

final class Design {
    final Context context;
    final boolean dark;
    final int paper, card, ink, subtle, border, tint, accent, onAccent;
    static final int FULL = -1, WRAP = -2;

    Design(Context c) {
        context = c;
        dark = (c.getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK)
                == Configuration.UI_MODE_NIGHT_YES;
        paper = dark ? 0xff111716 : 0xfff7f9f6;
        card = dark ? 0xff1d2523 : 0xffffffff;
        ink = dark ? 0xffeef4ef : 0xff162822;
        subtle = dark ? 0xffa0b4ad : 0xff576b64;
        border = dark ? 0xff34423d : 0xffdee6e0;
        tint = dark ? 0xff203d35 : 0xffe0f1e8;
        accent = dark ? 0xff86dbb9 : 0xff106549;
        onAccent = dark ? 0xff10221c : Color.WHITE;
    }

    int dp(float x) { return Math.round(x * context.getResources().getDisplayMetrics().density); }

    LinearLayout.LayoutParams box(int w, int h) {
        return new LinearLayout.LayoutParams(w > 0 ? dp(w) : w, h > 0 ? dp(h) : h);
    }
    LinearLayout.LayoutParams grow(int w, int h) {
        LinearLayout.LayoutParams p = box(w, h);
        p.weight = 1;
        return p;
    }
    LinearLayout stack(boolean vertical) {
        LinearLayout v = new LinearLayout(context);
        v.setOrientation(vertical ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
        v.setGravity(vertical ? Gravity.CENTER_HORIZONTAL : Gravity.CENTER_VERTICAL);
        return v;
    }
    TextView label(CharSequence s, float size, int color, boolean medium) {
        TextView t = new TextView(context);
        t.setText(s);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, size);
        t.setTextColor(color);
        t.setTypeface(Typeface.create(medium ? "sans-serif-medium" : "sans-serif", Typeface.NORMAL));
        t.setIncludeFontPadding(false);
        t.setLineSpacing(dp(3), 1);
        t.setGravity(Gravity.CENTER_VERTICAL);
        return t;
    }
    GradientDrawable surface(int fill, float radius, int line) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radius));
        if (line != 0) d.setStroke(Math.max(dp(.8f), 1), line);
        return d;
    }
    void touch(View v, int fill, int radius) {
        v.setBackground(new RippleDrawable(ColorStateList.valueOf(dark ? 0x25ffffff : 0x160c5138),
                surface(fill, radius, 0), surface(Color.WHITE, radius, 0)));
        v.setFocusable(true);
    }
    View action(String icon, String text, View.OnClickListener handler) {
        Glyph button = new Glyph(icon, ink, 22);
        button.setContentDescription(text);
        touch(button, Color.TRANSPARENT, 24);
        button.setOnClickListener(handler);
        return button;
    }

    final class Glyph extends View {
        String icon;
        int color;
        final int size;
        final Paint pen = new Paint(Paint.ANTI_ALIAS_FLAG);
        Glyph(String icon, int color, int size) {
            super(context);
            this.icon = icon;
            this.color = color;
            this.size = size;
        }
        @Override protected void onDraw(Canvas c) {
            float unit = dp(size) / 24f;
            c.translate((getWidth() - 24 * unit) / 2f, (getHeight() - 24 * unit) / 2f);
            c.scale(unit, unit);
            pen.setColor(color);
            pen.setStyle(Paint.Style.STROKE);
            pen.setStrokeWidth(1.85f);
            pen.setStrokeJoin(Paint.Join.ROUND);
            pen.setStrokeCap(Paint.Cap.ROUND);
            Path path = new Path();
            switch (icon) {
                case "menu":
                    c.drawLine(3, 7, 21, 7, pen);
                    c.drawLine(3, 15, 15, 15, pen);
                    break;
                case "new":
                    path.moveTo(12, 4); path.lineTo(7, 4); path.quadTo(3, 4, 3, 8);
                    path.lineTo(3, 17); path.quadTo(3, 21, 7, 21); path.lineTo(16, 21);
                    path.quadTo(20, 21, 20, 17); path.lineTo(20, 12);
                    path.moveTo(10, 11); path.lineTo(18, 3); path.quadTo(19.5f, 1.5f, 21, 3);
                    path.quadTo(22.5f, 4.5f, 21, 6); path.lineTo(13, 14);
                    path.lineTo(9, 15); path.close();
                    break;
                case "arrow":
                    pen.setStrokeWidth(2.2f);
                    path.moveTo(5, 11); path.lineTo(12, 4); path.lineTo(19, 11);
                    path.moveTo(12, 5); path.lineTo(12, 20);
                    break;
                case "stop":
                    pen.setStyle(Paint.Style.FILL);
                    c.drawRoundRect(5, 5, 19, 19, 3, 3, pen);
                    break;
                case "insert":
                    path.moveTo(18, 18); path.lineTo(6, 6); path.lineTo(6, 16);
                    path.moveTo(6, 6); path.lineTo(16, 6);
                    break;
                case "leaf":
                    path.moveTo(20, 3); path.cubicTo(17, 6, 5, 2, 5, 13);
                    path.cubicTo(5, 23, 23, 21, 20, 3); path.close();
                    path.moveTo(3, 21); path.lineTo(14, 11);
                    break;
                case "mail":
                    c.drawRoundRect(2, 5, 22, 19, 3, 3, pen);
                    path.moveTo(3, 7); path.lineTo(12, 13); path.lineTo(21, 7);
                    break;
                case "sun":
                    c.drawCircle(12, 12, 4.5f, pen);
                    for (int i=0; i<8; i++) {
                        c.drawLine(12, 1.8f, 12, 4, pen);
                        c.rotate(45, 12, 12);
                    }
                    break;
                case "copy":
                    c.drawRoundRect(8, 8, 21, 21, 3, 3, pen);
                    path.moveTo(4, 16); path.quadTo(2.5f, 16, 2.5f, 13);
                    path.lineTo(2.5f, 6); path.quadTo(2.5f, 2.5f, 6, 2.5f);
                    path.lineTo(13, 2.5f); path.quadTo(16, 2.5f, 16, 4.5f);
                    break;
                case "lock":
                    c.drawRoundRect(5, 10, 19, 21, 3, 3, pen);
                    path.moveTo(8, 10); path.lineTo(8, 7); path.cubicTo(8, 1, 16, 1, 16, 7);
                    path.lineTo(16, 10); path.moveTo(12, 14); path.lineTo(12, 16);
                    break;
                case "dot":
                    pen.setStyle(Paint.Style.FILL);
                    c.drawCircle(12, 12, 9, pen);
                    break;
                case "trash":
                    c.drawLine(3, 6, 21, 6, pen); c.drawLine(9, 3, 15, 3, pen);
                    path.moveTo(6, 6); path.lineTo(7, 20); path.lineTo(17, 20);
                    path.lineTo(18, 6); path.moveTo(10, 10); path.lineTo(10, 16);
                    path.moveTo(14, 10); path.lineTo(14, 16);
                    break;
            }
            c.drawPath(path, pen);
        }
    }
    ImageView mark(int corner) {
        ImageView m = new ImageView(context);
        m.setBackground(surface(context.getColor(R.color.brand_mint), corner, 0));
        m.setImageResource(R.drawable.mark);
        return m;
    }
}
