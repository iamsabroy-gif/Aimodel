package app.opachi;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.webkit.JavascriptInterface;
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

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/** Shows Opachi's own pages, served by the Python model running inside this app (opachi/phone.py). */
public class MainActivity extends Activity {
    private static final int PICK_FILES = 1, SAVE_BACKUP = 2, OPEN_BACKUP = 3;

    private FrameLayout frame;
    private WebView web;
    private TextView message;
    private ValueCallback<Uri[]> picked;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        frame = new FrameLayout(this);
        frame.setBackgroundColor(Color.rgb(15, 17, 21));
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
        work(() -> open(phone().callAttr("start", folder(), version()).toString()));
    }

    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    private void makeWeb() {
        web = new WebView(this);
        web.setBackgroundColor(Color.rgb(15, 17, 21));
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
        if (!Python.isStarted()) Python.start(new AndroidPlatform(getApplicationContext()));
        return Python.getInstance().getModule("opachi.phone");
    }

    private String folder() {
        return new File(getFilesDir(), "brain").getPath();
    }

    private String version() throws Exception {
        return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
    }

    private void open(String address) {
        runOnUiThread(() -> web.loadUrl(address));
    }

    private interface Task {
        void run() throws Exception;
    }

    private static final Object ONE_AT_A_TIME = new Object();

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
