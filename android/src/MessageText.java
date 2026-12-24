package com.upamune.hexrex;

import android.graphics.Typeface;
import android.text.*;
import android.text.style.*;
import java.util.regex.*;

/** Plain text with a small subset of Markdown. Never interpret HTML or open links. */
final class MessageText {
    static final Pattern INLINE = Pattern.compile("\\*\\*([^*\\n]+)\\*\\*|`([^`\\n]+)`");

    static CharSequence render(String text) {
        SpannableStringBuilder out = new SpannableStringBuilder();
        boolean code = false;
        for (String line : text.trim().split("\n", -1)) {
            if (line.startsWith("```")) { code = !code; continue; }
            if (out.length() > 0) out.append('\n');
            int start = out.length();
            if (code) {
                out.append(line);
                if (!line.isEmpty()) out.setSpan(new TypefaceSpan("monospace"), start, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                continue;
            }
            boolean heading = line.matches("^#{1,6} .+");
            if (heading) line = line.substring(line.indexOf(' ')+1);
            line = line.replaceFirst("^(\\s*)[-*] ", "$1•  ");
            Matcher match = INLINE.matcher(line);
            int offset = 0;
            while (match.find()) {
                out.append(line, offset, match.start());
                int at = out.length();
                boolean bold = match.group(1) != null;
                out.append(match.group(bold ? 1 : 2));
                out.setSpan(bold ? new StyleSpan(Typeface.BOLD) : new TypefaceSpan("monospace"),
                        at, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                offset = match.end();
            }
            out.append(line, offset, line.length());
            if (heading && out.length() > start) {
                out.setSpan(new StyleSpan(Typeface.BOLD), start, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                out.setSpan(new RelativeSizeSpan(1.08f), start, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            }
        }
        return out;
    }
}
