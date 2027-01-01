package app.opachi;

import android.app.Activity;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Build;
import android.os.IBinder;

/**
 * While you let other apps connect, this keeps Android from stopping Opachi, and shows a notification that says so.
 * It brings Opachi back when Android closed it anyway, when the phone restarts and when the app is updated.
 */
public class StayOn extends Service {
    static void set(Activity from, boolean on) {
        Intent service = new Intent(from, StayOn.class);
        choice(from).edit().putBoolean("on", on).apply();
        try {
            if (!on) {
                from.stopService(service);
                return;
            }
            if (Build.VERSION.SDK_INT >= 33) {  // it runs without this too, but then the notification is hidden
                if (from.checkSelfPermission("android.permission.POST_NOTIFICATIONS") != android.content.pm.PackageManager.PERMISSION_GRANTED) {
                    from.requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 5);
                }
            }
            if (Build.VERSION.SDK_INT >= 26) from.startForegroundService(service);
            else from.startService(service);
        } catch (RuntimeException e) {  // Android refuses when the app is not in front; the next time it is opened will do
            android.util.Log.w("Opachi", "can't stay on", e);
        }
    }

    private static SharedPreferences choice(Context in) {
        return in.getSharedPreferences("apps", MODE_PRIVATE);
    }

    public static class Boot extends BroadcastReceiver {
        @Override
        public void onReceive(Context in, Intent what) {
            if (!choice(in).getBoolean("on", false)) return;
            Intent service = new Intent(in, StayOn.class);
            try {
                if (Build.VERSION.SDK_INT >= 26) in.startForegroundService(service);
                else in.startService(service);
            } catch (RuntimeException e) {
                android.util.Log.w("Opachi", "can't come back by itself", e);
            }
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int id) {
        Notification.Builder note;
        if (Build.VERSION.SDK_INT >= 26) {
            getSystemService(NotificationManager.class).createNotificationChannel(
                    new NotificationChannel("on", "Other apps can connect", NotificationManager.IMPORTANCE_LOW));
            note = new Notification.Builder(this, "on");
        } else {
            note = new Notification.Builder(this);
        }
        Intent open = new Intent(this, MainActivity.class);
        startForeground(1, note.setSmallIcon(R.drawable.ic_on).setContentTitle("Opachi is on for other apps")
                .setContentText("Tap to open it. Switch this off in Brain.").setOngoing(true)
                .setContentIntent(PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE)).build());
        new Thread(() -> {
            synchronized (MainActivity.ONE_AT_A_TIME) {
                try {
                    MainActivity.start(this);  // also lets the other apps in, as you had it
                } catch (Exception e) {
                    android.util.Log.e("Opachi", "can't start for other apps", e);
                    stopSelf();
                }
            }
        }).start();
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
