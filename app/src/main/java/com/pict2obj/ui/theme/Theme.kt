package com.pict2obj.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val colors = darkColorScheme(
    primary = Color(0xFF4FC3F7),
    secondary = Color(0xFF66BB6A),
)

@Composable
fun Pict2ObjTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = colors, content = content)
}
