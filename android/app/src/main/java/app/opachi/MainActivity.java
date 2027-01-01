package app.opachi;

import android.annotation.SuppressLint;
import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.util.Base64;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.inputmethod.InputMethodManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.TextView;
import android.widget.Toast;

import com.chaquo.python.PyException;
import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;

/** Shows Opachi's own pages, served by the Python model running inside this app (opachi/phone.py). */
public class MainActivity extends Activity {
    private static final int PICK_FILES = 1, SAVE_BACKUP = 2, OPEN_BACKUP = 3, MICROPHONE = 4;

    private FrameLayout frame;
    private WebView web;
    private TextView message;
    private ValueCallback<Uri[]> picked;
    private PermissionRequest listening;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        frame = new FrameLayout(this);
        frame.setBackgroundColor(Color.rgb(16, 33, 27));
        message = new TextView(this);
        message.setText("Starting Opachi…");
        message.setTextColor(Color.rgb(200, 205, 215));
        message.setTextSize(16);
        message.setGravity(Gravity.CENTER);
        message.setPadding(48, 48, 48, 48);
        makeWeb();
        frame.addView(message, new FrameLayout.LayoutParams(-1, -1));
        // Android 15 draws apps behind the status bar and keyboard: keep the page clear of both
        frame.setOnApplyWindowInsetsListener((view, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets in = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                view.setPadding(in.left, in.top, in.right, in.bottom);
                return WindowInsets.CONSUMED;
            }
            view.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(),
                    insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
            return insets.consumeSystemWindowInsets();
        });
        setContentView(frame);
        work(() -> open(start(this)));
        // not again when Android rebuilds the screen or it is reopened from the recent apps
        if (state == null && (getIntent().getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) {
            takeIn(getIntent());
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        takeIn(intent);
    }

    // ---- "Share > Opachi" in another app
    private static final int MOST_BYTES = 18_000_000;  // the page's own limit for a file
    private final List<JSONObject> shared = new ArrayList<>();  // waiting for the page to ask for them
    private int sharedCount;

    /** Copy what was shared while we may still read it, then let the page ask whether to learn it. */
    private void takeIn(Intent intent) {
        String action = intent.getAction();
        boolean selected = Intent.ACTION_PROCESS_TEXT.equals(action);  // text marked in another app, then "Opachi" in its menu
        if (!selected && !Intent.ACTION_SEND.equals(action) && !Intent.ACTION_SEND_MULTIPLE.equals(action)) return;
        new Thread(() -> {
            List<Uri> files = new ArrayList<>();
            try {
                if (Intent.ACTION_SEND_MULTIPLE.equals(action)) {
                    List<Uri> all = intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM);
                    if (all != null) files.addAll(all);
                } else if (intent.getParcelableExtra(Intent.EXTRA_STREAM) != null) {
                    files.add(intent.getParcelableExtra(Intent.EXTRA_STREAM));
                }
            } catch (ClassCastException e) {
                files.clear();
            }
            CharSequence text = intent.getCharSequenceExtra(selected ? Intent.EXTRA_PROCESS_TEXT : Intent.EXTRA_TEXT);
            if (files.isEmpty() && text != null && text.toString().trim().length() > 0) {
                offer("text", text.toString().trim(), -1, null);
            }
            for (Uri file : files) takeInFile(file);
            runOnUiThread(() -> {
                // if you had been typing, the keyboard would come back over the buttons
                ((InputMethodManager) getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(web.getWindowToken(), 0);
                web.evaluateJavascript("window.opachiShared && opachiShared()", null);
            });
        }).start();
    }

    private void takeInFile(Uri file) {
        // only what the other app handed over: a file:// address could point at this app's own notes
        if (file == null || !"content".equals(file.getScheme())) {
            offer("error", "That file can't be opened.", -1, null);
            return;
        }
        String name = "shared file";
        try (Cursor row = getContentResolver().query(file, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (row != null && row.moveToFirst() && row.getString(0) != null) name = new File(row.getString(0)).getName();
        } catch (RuntimeException e) {
            android.util.Log.w("Opachi", "no name for a shared file", e);
        }
        int id;
        synchronized (shared) {
            id = sharedCount++;
        }
        File copy = sharedCopy(id);
        try {
            InputStream in = getContentResolver().openInputStream(file);
            if (in == null) throw new IOException("nothing to read");
            long size = 0;
            try (InputStream from = in; OutputStream to = new FileOutputStream(copy)) {
                byte[] part = new byte[65536];
                for (int n; (n = from.read(part)) > 0; ) {
                    size += n;
                    if (size > MOST_BYTES) break;
                    to.write(part, 0, n);
                }
            }
            if (size > MOST_BYTES) {
                copy.delete();
                offer("error", name + " is too big (the limit is 18 MB).", -1, null);
            } else {
                offer(null, null, id, name);
            }
        } catch (IOException | RuntimeException e) {
            copy.delete();
            android.util.Log.w("Opachi", "can't read a shared file", e);
            offer("error", name + " can't be opened.", -1, null);
        }
    }

    private File sharedCopy(int id) {
        return new File(getCacheDir(), "shared-" + id);
    }

    private void offer(String key, String value, int id, String name) {
        JSONObject one = new JSONObject();
        try {
            if (key != null) one.put(key, value);
            if (name != null) one.put("name", name).put("id", id);
        } catch (JSONException e) {
            return;
        }
        synchronized (shared) {
            shared.add(one);
        }
    }

    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    private void makeWeb() {
        web = new WebView(this);
        web.setBackgroundColor(Color.rgb(16, 33, 27));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.addJavascriptInterface(new Page(), "OpachiPhone");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri to = request.getUrl();
                if ("127.0.0.1".equals(to.getHost())) return false;
                try {  // any other page opens in the browser, never in here
                    startActivity(new Intent(Intent.ACTION_VIEW, to));
                } catch (ActivityNotFoundException e) {
                    say("No app can open that link.");
                }
                return true;
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                message.setVisibility(View.GONE);
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            /** The page's microphone button: only our own page, only sound, and only if you allow it. */
            @Override
            public void onPermissionRequest(PermissionRequest request) {
                String[] wanted = request.getResources();
                if (!"127.0.0.1".equals(request.getOrigin().getHost()) || wanted.length != 1
                        || !PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(wanted[0])) {
                    request.deny();
                } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(wanted);
                } else {
                    if (listening != null) listening.deny();
                    listening = request;
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MICROPHONE);
                }
            }

            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (picked != null) picked.onReceiveValue(null);
                picked = callback;
                // phones label notes and data files in many ways, so show every file; the model checks the type
                Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                        .setType("*/*").putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                if (!launch(pick, PICK_FILES)) {
                    picked = null;
                    return false;
                }
                return true;
            }
        });
        frame.addView(web, 0, new FrameLayout.LayoutParams(-1, -1));
    }

    /** What the page may ask the app to do. */
    private class Page {
        /** What was shared and not shown yet, as JSON: [{"text"}, {"name", "id"}, {"error"}]. */
        @JavascriptInterface
        public String takeShared() {
            synchronized (shared) {
                String all = new JSONArray(shared).toString();
                shared.clear();
                return all;
            }
        }

        /** One shared file's contents, once. */
        @JavascriptInterface
        public String sharedFile(int id) {
            File copy = sharedCopy(id);
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            try {
                MainActivity.copy(new FileInputStream(copy), bytes);
            } catch (IOException e) {
                return "";
            } finally {
                copy.delete();
            }
            return Base64.encodeToString(bytes.toByteArray(), Base64.NO_WRAP);
        }

        @JavascriptInterface
        public void dropShared(int id) {
            sharedCopy(id).delete();
        }

        /** Keep running while other apps may ask Opachi something. */
        @JavascriptInterface
        public void stayOn(boolean on) {
            runOnUiThread(() -> StayOn.set(MainActivity.this, on));
        }

        @JavascriptInterface
        public void backup() {
            runOnUiThread(() -> launch(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE).setType("application/zip")
                    .putExtra(Intent.EXTRA_TITLE, "opachi-backup.zip"), SAVE_BACKUP));
        }

        @JavascriptInterface
        public void restore() {
            runOnUiThread(() -> launch(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), OPEN_BACKUP));
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == PICK_FILES) {
            if (picked != null) picked.onReceiveValue(files(result, data));
            picked = null;
            return;
        }
        if (result != RESULT_OK || data == null || data.getData() == null) return;
        Uri chosen = data.getData();
        File temporary = new File(getCacheDir(), "backup.zip");
        if (request == SAVE_BACKUP) {
            work(() -> {
                try {
                    phone().callAttr("backup", folder(), temporary.getPath());
                    copy(new FileInputStream(temporary), getContentResolver().openOutputStream(chosen, "wt"));
                    say("Backup saved.");
                } finally {
                    temporary.delete();
                }
            });
        } else if (request == OPEN_BACKUP) {
            work(() -> {
                try {
                    copy(getContentResolver().openInputStream(chosen), new FileOutputStream(temporary));
                    open(phone().callAttr("restore", folder(), temporary.getPath()).toString());
                    say("Backup restored.");
                } finally {
                    temporary.delete();
                }
            });
        }
    }

    @Override
    public void onRequestPermissionsResult(int request, String[] names, int[] results) {
        super.onRequestPermissionsResult(request, names, results);
        if (request != MICROPHONE || listening == null) return;
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) listening.grant(listening.getResources());
        else listening.deny();
        listening = null;
    }

    private static Uri[] files(int result, Intent data) {
        if (result != RESULT_OK || data == null) return null;
        if (data.getClipData() != null) {
            Uri[] all = new Uri[data.getClipData().getItemCount()];
            for (int i = 0; i < all.length; i++) all[i] = data.getClipData().getItemAt(i).getUri();
            return all;
        }
        return data.getData() == null ? null : new Uri[]{data.getData()};
    }

    private boolean launch(Intent intent, int code) {
        try {
            startActivityForResult(intent, code);
            return true;
        } catch (ActivityNotFoundException e) {
            say("This phone has no file picker.");
            return false;
        }
    }

    // ---- the Python side
    private PyObject phone() {
        return phone(this);
    }

    private String folder() {
        return folder(this);
    }

    private static PyObject phone(Context in) {
        if (!Python.isStarted()) Python.start(new AndroidPlatform(in.getApplicationContext()));
        return Python.getInstance().getModule("opachi.phone");
    }

    private static String folder(Context in) {
        return new File(in.getFilesDir(), "brain").getPath();
    }

    /** Starts Opachi, or finds the one already running, and says where its page is. Call it with ONE_AT_A_TIME held. */
    static String start(Context in) throws Exception {
        // the program that runs the models (android/build_helper.sh); Android lets an app run only what came inside it
        String engine = new File(in.getApplicationInfo().nativeLibraryDir, "libllama-server.so").getPath();
        String version = in.getPackageManager().getPackageInfo(in.getPackageName(), 0).versionName;
        return phone(in).callAttr("start", folder(in), version, engine).toString();
    }

    private void open(String address) {
        runOnUiThread(() -> web.loadUrl(address));
    }

    private interface Task {
        void run() throws Exception;
    }

    static final Object ONE_AT_A_TIME = new Object();

    private void work(Task task) {
        new Thread(() -> {
            synchronized (ONE_AT_A_TIME) {
                try {
                    task.run();
                } catch (Exception e) {
                    String text = e instanceof PyException && e.getMessage() != null
                            ? e.getMessage().replaceFirst("^\\w+: ", "") : String.valueOf(e.getMessage());
                    android.util.Log.e("Opachi", "failed", e);
                    say(text);
                    runOnUiThread(() -> message.setText("Something went wrong:\n" + text));
                }
            }
        }).start();
    }

    private void say(String text) {
        runOnUiThread(() -> Toast.makeText(this, text, Toast.LENGTH_LONG).show());
    }

    private static void copy(InputStream from, OutputStream to) throws IOException {
        if (from == null || to == null) throw new IOException("That file can't be opened.");
        try (InputStream in = from; OutputStream out = to) {
            byte[] part = new byte[65536];
            for (int n; (n = in.read(part)) > 0; ) out.write(part, 0, n);
        }
    }

    @Override
    public void onBackPressed() {
        moveTaskToBack(true);  // keep the model loaded, so coming back is instant
    }

    @Override
    protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }
}
