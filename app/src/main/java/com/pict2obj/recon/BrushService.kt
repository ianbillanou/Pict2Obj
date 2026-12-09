package com.pict2obj.recon

import android.app.Service
import android.content.Intent
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.system.Os
import android.util.Log

/**
 * Runs the GPU splat trainer (Brush) in its own process (":gpu"), so a crash in the graphics
 * driver or in Brush cannot close the app: the app sees the process die and falls back to the CPU.
 * Protocol: [MSG_TRAIN] (data: dataset, export dir/name, options; replyTo: client) then
 * [MSG_PROGRESS] (arg1 = iteration, arg2 = splats) and finally [MSG_DONE] (arg1 = result code).
 */
class BrushService : Service() {
    @Volatile private var cancelled = false
    private var worker: Thread? = null

    private val messenger = Messenger(
        Handler(Looper.getMainLooper()) { msg ->
            when (msg.what) {
                MSG_TRAIN -> start(msg.data.getString(KEY_DATASET)!!, msg.data.getString(KEY_EXPORT_DIR)!!,
                    msg.data.getString(KEY_EXPORT_NAME)!!, msg.data.getIntArray(KEY_OPTIONS)!!, msg.replyTo)
                MSG_CANCEL -> cancelled = true
            }
            true
        },
    )

    override fun onCreate() {
        super.onCreate()
        // Brush's GPU layer (cubecl) keeps a compiled-kernel cache under the user's home or the
        // temporary folder; on Android neither is set, and the default (/data/local/tmp) is not
        // writable by apps.
        val cache = cacheDir.absolutePath
        for (name in listOf("HOME", "TMPDIR", "XDG_CACHE_HOME")) {
            runCatching { Os.setenv(name, cache, true) }
        }
    }

    override fun onBind(intent: Intent): IBinder = messenger.binder

    override fun onUnbind(intent: Intent): Boolean {
        cancelled = true
        return false
    }

    private fun start(dataset: String, exportDir: String, exportName: String, options: IntArray, client: Messenger) {
        if (worker?.isAlive == true) return
        cancelled = false
        // Brush's async code runs on this thread: give it a desktop-sized stack.
        worker = Thread(null, {
            val result = BrushTrainer.trainNative(dataset, exportDir, exportName, options) { iteration, splats ->
                runCatching { client.send(Message.obtain(null, MSG_PROGRESS, iteration, splats)) }
                !cancelled
            }
            Log.i(TAG, "Brush finished with code $result")
            runCatching { client.send(Message.obtain(null, MSG_DONE, result, 0)) }
        }, "brush-train", STACK_BYTES).apply { start() }
    }

    companion object {
        private const val TAG = "BrushService"
        private const val STACK_BYTES = 64L shl 20
        const val PROCESS_SUFFIX = ":gpu"
        const val MSG_TRAIN = 1
        const val MSG_CANCEL = 2
        const val MSG_PROGRESS = 3
        const val MSG_DONE = 4
        const val KEY_DATASET = "dataset"
        const val KEY_EXPORT_DIR = "export_dir"
        const val KEY_EXPORT_NAME = "export_name"
        const val KEY_OPTIONS = "options"
    }
}
