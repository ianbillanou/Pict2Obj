package com.pict2obj

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import com.pict2obj.ui.arphoto.ArPhotoScreen
import com.pict2obj.ui.capture.CaptureScreen
import com.pict2obj.ui.home.HomeScreen
import com.pict2obj.ui.home.IncomingImport
import com.pict2obj.ui.scan.ScanScreen
import com.pict2obj.ui.settings.SettingsScreen
import com.pict2obj.ui.theme.Pict2ObjTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Not on re-creation (rotation, process restore): that intent was already handled.
        if (savedInstanceState == null) receive(intent)
        setContent {
            Pict2ObjTheme {
                Pict2ObjApp()
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        receive(intent)
    }

    /** A file shared to or opened with Pict2Obj ("Partager", "Ouvrir avec"): import it as a scan. */
    private fun receive(intent: Intent?) {
        val uri: Uri? = when (intent?.action) {
            Intent.ACTION_VIEW -> intent.data
            Intent.ACTION_SEND -> if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(Intent.EXTRA_STREAM)
            }
            else -> null
        }
        if (uri != null) IncomingImport.offer(uri)
    }
}

private enum class Screen { Home, Capture, Scan, ArPhoto, Settings }

@Composable
private fun Pict2ObjApp() {
    var screen by rememberSaveable { mutableStateOf(Screen.Home) }
    var openScanId by rememberSaveable { mutableStateOf<String?>(null) }
    val incoming by IncomingImport.pending.collectAsState()
    // A shared scan is imported on the home screen; never interrupt a capture in progress
    // (the import then starts when the capture is left).
    LaunchedEffect(incoming) {
        if (incoming != null && screen != Screen.Capture) screen = Screen.Home
    }
    when (screen) {
        Screen.Home -> HomeScreen(
            onNewScan = { screen = Screen.Capture },
            onOpenSettings = { screen = Screen.Settings },
            onOpenScan = { id ->
                openScanId = id
                screen = Screen.Scan
            },
        )
        Screen.Capture -> CaptureScreen(onExit = { screen = Screen.Home })
        Screen.Settings -> SettingsScreen(onBack = { screen = Screen.Home })
        Screen.Scan -> {
            val id = openScanId
            if (id != null) {
                ScanScreen(
                    scanId = id,
                    onBack = { screen = Screen.Home },
                    onOpenArPhoto = { screen = Screen.ArPhoto },
                )
            } else {
                LaunchedEffect(Unit) { screen = Screen.Home }
            }
        }
        Screen.ArPhoto -> {
            val id = openScanId
            if (id != null) {
                ArPhotoScreen(scanId = id, onBack = { screen = Screen.Scan })
            } else {
                LaunchedEffect(Unit) { screen = Screen.Home }
            }
        }
    }
}
