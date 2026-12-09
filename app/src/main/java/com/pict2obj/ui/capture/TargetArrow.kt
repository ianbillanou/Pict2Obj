package com.pict2obj.ui.capture

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.unit.dp
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * Big arrow near the screen edge pointing towards the least-covered direction tile.
 * [angleDeg]: 0 = right, 90 = down (screen coordinates).
 */
@Composable
fun TargetArrow(angleDeg: Float, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        val rad = Math.toRadians(angleDeg.toDouble())
        val dx = cos(rad).toFloat()
        val dy = sin(rad).toFloat()
        val margin = 56.dp.toPx()
        // Distance from the centre to the edge (minus margin) along the arrow direction.
        val reach = min(
            if (abs(dx) > 1e-3f) (size.width / 2f - margin) / abs(dx) else Float.MAX_VALUE,
            if (abs(dy) > 1e-3f) (size.height / 2f - margin) / abs(dy) else Float.MAX_VALUE,
        )
        val tip = Offset(size.width / 2f + dx * reach, size.height / 2f + dy * reach)
        val length = 44.dp.toPx()
        val half = 26.dp.toPx()
        val path = Path().apply {
            moveTo(tip.x, tip.y)
            lineTo(tip.x - length, tip.y - half)
            lineTo(tip.x - length * 0.7f, tip.y)
            lineTo(tip.x - length, tip.y + half)
            close()
        }
        rotate(angleDeg, pivot = tip) {
            drawPath(path, Color(0xFFFF8C1A))
            drawPath(path, Color.Black.copy(alpha = 0.8f), style = Stroke(width = 3.dp.toPx()))
        }
    }
}
