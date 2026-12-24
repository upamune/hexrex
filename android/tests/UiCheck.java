package com.upamune.hexrex;

import android.app.*;
import android.content.*;
import android.os.*;
import android.graphics.*;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.concurrent.atomic.*;

final class UiCheck {
    static View find(View v,String key) {
        if (key.equals(v.getContentDescription()) || (key.equals("editor") && v instanceof EditText)
                || (v instanceof TextView && ((TextView)v).getText().toString().contains(key))) return v;
        if(v instanceof ViewGroup) {
            ViewGroup group=(ViewGroup)v;
            for(int i=0;i<group.getChildCount();i++){
                View item=find(group.getChildAt(i),key); if(item!=null)return item;
            }
        }
        return null;
    }

    static void remeasure(View v) {
        v.forceLayout();
        if (v instanceof ViewGroup group)
            for(int i=0; i<group.getChildCount();i++) remeasure(group.getChildAt(i));
    }
    static void snap(Instrumentation test, Activity a, String name) {
        test.runOnMainSync(()->{
            View v=a.findViewById(android.R.id.content);
            int w=v.getWidth(),h=v.getHeight();
            {
                if(w==0||h==0){w=1080; h=2370;}
                remeasure(v);
                v.measure(View.MeasureSpec.makeMeasureSpec(w,View.MeasureSpec.EXACTLY),
                        View.MeasureSpec.makeMeasureSpec(h,View.MeasureSpec.EXACTLY));
                v.layout(0,0,w,h);
            }
            Bitmap b=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);
            v.draw(new Canvas(b));
            try(FileOutputStream f=a.openFileOutput(name+".png",0)) { b.compress(Bitmap.CompressFormat.PNG,100,f); }
            catch(Exception e){throw new RuntimeException(e);}
        });
    }

    static void run(Instrumentation test) {
        Bundle r=new Bundle(); int status=0;
        try {
            Context ctx=test.getTargetContext();
            if (!Storage.NAME.equals("qa-conversation")) throw new IllegalStateException("Require test storage");
            ctx.getSharedPreferences(Storage.NAME,0).edit().clear().commit();
            Activity a=test.startActivitySync(new Intent(ctx,Chat.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            View root=a.findViewById(android.R.id.content);
            AtomicBoolean ready=new AtomicBoolean();
            for(int i=0;i<100&&!ready.get();i++){
                SystemClock.sleep(200);
                test.runOnMainSync(()->ready.set(find(root,"NPU")!=null));
            }
            snap(test,a,"start");
            if(!ready.get())throw new Exception("Not ready");
            if(new File(ctx.getFilesDir(),"lfm3-1.7b-hx4-full.hxr").exists()
                    && new File(ctx.getFilesDir(),"lfm3-1.7b-w4a8.hxr").exists()) {
                boolean w4 = new File(ctx.getFilesDir(),"w4a8.enabled").exists();
                for (boolean next : new boolean[]{!w4,w4}) {
                    ready.set(false);
                    test.runOnMainSync(() -> ((Chat)a).info().getButton(DialogInterface.BUTTON_NEUTRAL).performClick());
                    for(int i=0;i<125&&!ready.get();i++){
                        SystemClock.sleep(200);
                        test.runOnMainSync(()->ready.set(find(root,next ? "W4A8  ·  NPU" : "HX4  ·  NPU")!=null));
                    }
                    if(!ready.get())throw new Exception("Target switch failed");
                }
                r.putString("targets","W4A8 and HX4 passed");
            }
            test.runOnMainSync(()->{
                ((EditText)find(root,"editor")).setText("「少し遅れます」を仕事相手に送る短いメールにして。");
                find(root,"送信").performClick();
            });
            SystemClock.sleep(1000);
            snap(test,a,"progress");
            AtomicBoolean done=new AtomicBoolean();
            for(int i=0;i<500&&!done.get();i++){
                SystemClock.sleep(200);
                test.runOnMainSync(()->done.set(find(root,"生成を停止")==null));
            }
            snap(test,a,"answer");
            test.runOnMainSync(()-> {
                View speed=find(root,"tokens");
                if (speed!=null) r.putString("speed",((TextView)speed).getText().toString());
                ((EditText)find(root,"editor")).setText("柔らかい表現にして。");
                find(root,"送信").performClick();
            });
            SystemClock.sleep(600);
            test.runOnMainSync(()->{
                View stop=find(root,"生成を停止");
                if(stop!=null)stop.performClick();
            });
            for(int i=0;i<100;i++){
                test.runOnMainSync(()->done.set(find(root,"中断しました")!=null));
                if(done.get())break;
                SystemClock.sleep(100);
            }
            if(!done.get() || !r.containsKey("speed"))throw new Exception("Response or cancellation failed");
            test.runOnMainSync(()->{
                ((EditText)find(root,"editor")).setText("書きかけの入力");
                a.finish();
            });
            test.waitForIdleSync();
            Activity next=test.startActivitySync(new Intent(ctx,Chat.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            test.runOnMainSync(()->{
                View v=next.findViewById(android.R.id.content);
                done.set(find(v,"書きかけの入力")!=null && find(v,"tokens")!=null);
                next.finish();
            });
            if(!done.get())throw new Exception("Did not restore history and draft");
            r.putString("state","cancel and restore passed");
            status=-1;
        } catch(Throwable t) { r.putString("error",android.util.Log.getStackTraceString(t)); }
        test.finish(status,r);
    }
}
