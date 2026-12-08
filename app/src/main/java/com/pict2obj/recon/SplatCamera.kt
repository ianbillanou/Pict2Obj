package com.pict2obj.recon

import com.pict2obj.scans.ScanFrame
import com.pict2obj.studio.StudioView
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Camera for the native renderer: world→camera [rotation] (row-major, OpenCV axes: x right,
 * y down, z forward), [translation], and pixel = [affine] · (x/z, y/z, 1).
 */
class SplatCamera(
    val rotation: FloatArray,
    val translation: FloatArray,
    val affine: FloatArray,
    val width: Int,
    val height: Int,
) {
    companion object {
        /**
         * Camera of a studio view: the ARCore photo camera (with the view's pose correction)
         * followed by the 2D framing, scaled from [viewSize] to [size].
         */
        fun forStudioView(frame: ScanFrame, view: StudioView, viewSize: Int, size: Int): SplatCamera {
            val photoToView = view.photoToView
            val cx = frame.cx + view.poseCorrection[0]
            val cy = frame.cy + view.poseCorrection[1]
            val m = frame.cameraToWorld
            // ARCore/OpenGL camera (y up, looks down -z) → OpenCV camera: flip y and z axes.
            val r = floatArrayOf(
                m[0], m[4], m[8],
                -m[1], -m[5], -m[9],
                -m[2], -m[6], -m[10],
            )
            val pos = frame.position
            val t = FloatArray(3) { i -> -(r[i * 3] * pos[0] + r[i * 3 + 1] * pos[1] + r[i * 3 + 2] * pos[2]) }
            val s = size.toFloat() / viewSize
            val a = FloatArray(6)
            for (row in 0..1) {
                val m0 = photoToView[row * 3]
                val m1 = photoToView[row * 3 + 1]
                val m2 = photoToView[row * 3 + 2]
                a[row * 3] = s * m0 * frame.fx
                a[row * 3 + 1] = s * m1 * frame.fy
                a[row * 3 + 2] = s * (m0 * cx + m1 * cy + m2)
            }
            return SplatCamera(r, t, a, size, size)
        }

        /** Orbit camera looking at [target] from azimuth/elevation (degrees), world +Y up. */
        fun orbit(
            target: FloatArray,
            azimuthDeg: Float,
            elevationDeg: Float,
            distance: Float,
            size: Int,
            focalFactor: Float = FOCAL_FACTOR,
        ): SplatCamera {
            val az = Math.toRadians(azimuthDeg.toDouble())
            val el = Math.toRadians(elevationDeg.toDouble())
            val eye = floatArrayOf(
                target[0] + distance * (cos(el) * sin(az)).toFloat(),
                target[1] + distance * sin(el).toFloat(),
                target[2] + distance * (cos(el) * cos(az)).toFloat(),
            )
            val f = normalize(floatArrayOf(target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]))
            val right = normalize(cross(f, floatArrayOf(0f, 1f, 0f)))
            val down = cross(f, right)
            val r = floatArrayOf(right[0], right[1], right[2], down[0], down[1], down[2], f[0], f[1], f[2])
            val t = FloatArray(3) { i -> -(r[i * 3] * eye[0] + r[i * 3 + 1] * eye[1] + r[i * 3 + 2] * eye[2]) }
            val focal = size * focalFactor
            val a = floatArrayOf(focal, 0f, size / 2f, 0f, focal, size / 2f)
            return SplatCamera(r, t, a, size, size)
        }

        /** Distance at which a sphere of [radius] fills [fill] of the orbit camera's half-width. */
        fun framingDistance(radius: Float, fill: Float = 0.85f): Float = radius * 2f * FOCAL_FACTOR / fill

        private const val FOCAL_FACTOR = 1.2f

        private fun cross(a: FloatArray, b: FloatArray) = floatArrayOf(
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

        private fun normalize(v: FloatArray): FloatArray {
            val n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            return floatArrayOf(v[0] / n, v[1] / n, v[2] / n)
        }
    }
}
