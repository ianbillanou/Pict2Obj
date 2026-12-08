package com.pict2obj

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import com.pict2obj.ui.capture.CaptureScreen
import com.pict2obj.ui.home.HomeScreen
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

private enum class Screen { Home, Capture }

@Composable
private fun Pict2ObjApp() {
    var screen by rememberSaveable { mutableStateOf(Screen.Home) }
    when (screen) {
        Screen.Home -> HomeScreen(onNewScan = { screen = Screen.Capture })
        Screen.Capture -> CaptureScreen(onExit = { screen = Screen.Home })
    }
}
