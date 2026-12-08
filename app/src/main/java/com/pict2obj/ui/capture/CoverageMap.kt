package com.pict2obj.ui.capture

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import com.pict2obj.capture.CoverageModel

/**
 * Top view of the coverage dome: outer ring = low shots, centre = shots from above.
 * Rotated so the user's current position is always at the bottom of the map.
 */
@Composable
fun CoverageMap(
    sectors: List<CoverageModel.Sector>,
    filled: List<Boolean>,
    currentSector: Int?,
    cameraAzimuthDeg: Float,
    modifier: Modifier = Modifier,
) {
    val ringCount = (sectors.maxOfOrNull { it.ring } ?: 0) + 1
    Canvas(modifier) {
        val radius = size.minDimension / 2f
        val ringWidth = radius / ringCount
        val center = Offset(size.width / 2f, size.height / 2f)
        drawCircle(Color.Black.copy(alpha = 0.35f), radius, center)
        rotate(degrees = 90f - cameraAzimuthDeg, pivot = center) {
            sectors.forEachIndexed { i, sector ->
                val outer = radius - sector.ring * ringWidth
                val inner = outer - ringWidth
                val mid = (outer + inner) / 2f
                val color = when {
                    i == currentSector -> Color(0xFFFFD81A)
                    filled.getOrElse(i) { false } -> Color(0xFF4CFF66)
                    else -> Color.White.copy(alpha = 0.35f)
                }
                val sweep = sector.azimuthMaxDeg - sector.azimuthMinDeg
                drawArc(
                    color = color,
                    startAngle = sector.azimuthMinDeg + GAP_DEG / 2f,
                    sweepAngle = sweep - GAP_DEG,
                    useCenter = false,
                    topLeft = Offset(center.x - mid, center.y - mid),
                    size = Size(mid * 2f, mid * 2f),
                    style = Stroke(width = ringWidth * 0.8f),
                )
            }
        }
        // The user stands at the bottom of the map.
        drawCircle(Color(0xFFFFD81A), radius * 0.07f, Offset(center.x, center.y + radius + radius * 0.02f))
    }
}

private const val GAP_DEG = 3f
