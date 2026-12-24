package com.upamune.hexrex;

import android.app.Instrumentation;
import android.content.*;
import android.os.*;
import org.json.*;

public class Smoke extends Instrumentation {
    private boolean ui;
    @Override public void onCreate(Bundle b) { ui=b!=null && b.containsKey("ui"); start(); }
    @Override public void onStart() {
        if(ui){ UiCheck.run(this);return; }
        Context app=getTargetContext();
        ServiceConnection conn=new ServiceConnection(){
            public void onServiceConnected(ComponentName n,IBinder b){}
            public void onServiceDisconnected(ComponentName n){}
        };
        Bundle result=new Bundle();
        int code=0;
        try {
            if(!app.bindService(new Intent(app,Engine.class),conn,Context.BIND_AUTO_CREATE))
                throw new Exception("Cannot bind");
            LocalChat chat=new LocalChat(app.getFilesDir());
            JSONObject health=null;
            for(int i=0;i<80;i++) {
                try { health=chat.health(); break; } catch(Exception e){ if(i==79)throw e; Thread.sleep(250); }
            }
            result.putString("health",health.toString());
            if(!health.getBoolean("cdsp") || !health.getBoolean("draft_cdsp")) throw new Exception("CDSP missing");
            JSONArray messages=new JSONArray();
            for(String text:new String[]{"週末に家でできる気分転換を、3つ教えて。","そのうちお金がかからないものを一つ選んで、やり方を教えて。"}) {
                messages.put(new JSONObject().put("role","user").put("content",text));
                StringBuilder answer=new StringBuilder();
                String key="turn"+messages.length();
                chat.send(messages, e -> {
                    if(e.has("hexrex_prefill"))return;
                    if(e.has("error"))throw new Exception(e.toString());
                    JSONObject choice=e.getJSONArray("choices").getJSONObject(0);
                    answer.append(choice.getJSONObject("delta").optString("content",""));
                    if(e.has("hexrex_metrics")) {
                        if(!"stop".equals(choice.getString("finish_reason")))throw new Exception("Truncated");
                        result.putString(key,e.getJSONObject("hexrex_metrics").toString());
                    }
                });
                if (answer.length()==0 || !result.containsKey(key))throw new Exception("Incomplete");
                result.putString(key+"text",answer.toString());
                messages.put(new JSONObject().put("role","assistant").put("content",answer.toString()));
            }
            code=-1;
        }catch(Throwable t){result.putString("error",android.util.Log.getStackTraceString(t));}
        finally {app.unbindService(conn);}
        finish(code,result);
    }
}
