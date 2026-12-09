package com.pict2obj

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import com.pict2obj.ui.arphoto.ArPhotoScreen
import com.pict2obj.ui.capture.CaptureScreen
import com.pict2obj.ui.home.HomeScreen
import com.pict2obj.ui.scan.ScanScreen
import com.pict2obj.ui.settings.SettingsScreen
import com.pict2obj.ui.theme.Pict2ObjTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            Pict2ObjTheme {
                Pict2ObjApp()
            }
        }
    }
}

private enum class Screen { Home, Capture, Scan, ArPhoto, Settings }

@Composable
private fun Pict2ObjApp() {
    var screen by rememberSaveable { mutableStateOf(Screen.Home) }
    var openScanId by rememberSaveable { mutableStateOf<String?>(null) }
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
