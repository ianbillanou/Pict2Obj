package com.pict2obj.capture

import android.util.Log
import com.google.ar.core.Pose
import org.opencv.android.OpenCVLoader
import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfPoint3f
import org.opencv.core.Point
import org.opencv.core.Point3
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.ArucoDetector
import org.opencv.objdetect.CharucoBoard
import org.opencv.objdetect.CharucoDetector
import org.opencv.objdetect.Objdetect
import kotlin.math.max
import kotlin.math.sqrt

/** Pose of the camera in the sheet frame (origin = sheet centre, +Y up, metres, OpenGL camera). */
data class SheetPose(
    val cameraToSheet: Pose,
    val markerCount: Int,
    val rmsErrorPx: Double,
    /** 1 = original sheet (10 markers), 2 = full-page ChArUco sheet A4, 3 = the same sheet in A3. */
    val layout: Int = 1,
    /** Chessboard corners used (ChArUco sheets only). */
    val cornerCount: Int = 0,
)

/**
 * Printed marker sheets. Markers are searched with DICT_4X4_100, whose first 50 markers are
 * DICT_4X4_50 (same error correction), so all sheets are found in one pass. Sheet frame: origin at the page centre, X towards
 * the page's right edge, Z towards its bottom edge, Y out of the page.
 * - v1 (tools/make_marker_sheet.py): 10 markers of 32 mm (ids 0..9) around the border.
 * - v2 (tools/make_charuco_sheet.py, assets/pict2obj_feuille_A4.pdf): full-page ChArUco board,
 *   7 × 10 squares of 26 mm, markers of 19.5 mm (ids 10..44), plain grey centre (5 × 6 squares).
 *   Needs at least 4 markers; uses marker corners plus the chessboard corners around them.
 * - v2 A3 (layout 3, assets/pict2obj_feuille_A3.pdf): the A4 v2 design scaled by √2 (squares of
 *   36.8 mm), markers ids 50..84 of DICT_4X4_100, so the format is told by the markers alone.
 */
object MarkerSheet {
    private const val TAG = "MarkerSheet"
    private const val MARKER_SIZE_M = 0.032
    private val MARKER_CENTERS_M: List<Pair<Double, Double>> =
        listOf(-0.081, 0.081).flatMap { x -> listOf(-0.1245, -0.0415, 0.0415, 0.1245).map { z -> x to z } } +
            listOf(0.0 to -0.1245, 0.0 to 0.1245)
    private const val MIN_MARKERS = 2
    private const val MIN_MARKERS_V2 = 4

    // v2 ChArUco sheets; must match tools/make_charuco_sheet.py (A3 = A4 design × √2).
    private const val V2_SQUARES_X = 7
    private const val V2_SQUARES_Y = 10
    private const val V2_MARKERS = V2_SQUARES_X * V2_SQUARES_Y / 2
    private const val V2_SQUARE_M = 0.026
    private const val V2_MARKER_M = 0.0195
    private const val V2_FIRST_ID = 10
    private const val A3_FIRST_ID = 50
    /** A3 / A4 length ratio of the printed sheet. */
    val A3_SCALE = sqrt(2.0)
    private val V2_GREY_COLS = 1..5
    private val V2_GREY_ROWS = 2..7
    private const val MAX_RMS_PX = 3.0
    // v2 (ChArUco) : beaucoup plus de points et coins d'échiquier sous-pixel, mais l'impression
    // et la planéité du papier ajoutent quelques px à 4000 de large : seuil plus souple.
    private const val MAX_RMS_PX_V2 = 5.0
    private const val DETECTION_WIDTH = 2000

    private val ready: Boolean by lazy {
        OpenCVLoader.initLocal().also { if (!it) Log.e(TAG, "OpenCV failed to load") }
    }
    private val dictionary by lazy { Objdetect.getPredefinedDictionary(Objdetect.DICT_4X4_100) }
    private val detector by lazy { ArucoDetector(dictionary) }

    private class Charuco(
        val layout: Int,
        val firstId: Int,
        val detector: CharucoDetector,
        val markerCorners: Map<Int, List<Point3>>,
        val chessCorners: List<Point3>,
        val usable: Set<Int>,
    ) {
        fun owns(id: Int) = id >= firstId && id < firstId + V2_MARKERS
    }

    private val a4 by lazy { charuco(layout = 2, firstId = V2_FIRST_ID, scale = 1.0) }
    private val a3 by lazy { charuco(layout = 3, firstId = A3_FIRST_ID, scale = A3_SCALE) }

    private fun charuco(layout: Int, firstId: Int, scale: Double): Charuco {
        val ids = MatOfInt(*IntArray(V2_MARKERS) { firstId + it })
        val square = V2_SQUARE_M * scale
        val board = CharucoBoard(
            Size(V2_SQUARES_X.toDouble(), V2_SQUARES_Y.toDouble()),
            square.toFloat(), (V2_MARKER_M * scale).toFloat(), dictionary, ids,
        )
        val boardIds = board.ids.toArray()
        // Board coordinates: origin at the top-left corner, x right, y down the page (= sheet Z).
        val originX = -V2_SQUARES_X * square / 2
        val originZ = -V2_SQUARES_Y * square / 2
        val toSheet = { p: Point3 -> Point3(p.x + originX, 0.0, p.y + originZ) }
        val markers = board.objPoints.mapIndexed { k, m -> boardIds[k] to m.toArray().map(toSheet) }.toMap()
        val chess = board.chessboardCorners.toArray().map(toSheet)
        val usable = chess.indices.filter { id ->
            val c = id % (V2_SQUARES_X - 1) + 1
            val r = id / (V2_SQUARES_X - 1) + 1
            // A corner is a sharp X only if the four squares around it are printed (not grey).
            listOf(c - 1, c).all { cc -> listOf(r - 1, r).all { rr -> !(cc in V2_GREY_COLS && rr in V2_GREY_ROWS) } }
        }.toSet()
        return Charuco(layout, firstId, CharucoDetector(board), markers, chess, usable)
    }

    /** Runs on the saving thread. [luma] is the Y plane (width × height) of the photo. */
    @Synchronized
    fun locate(luma: ByteArray, width: Int, height: Int, fx: Float, fy: Float, cx: Float, cy: Float): SheetPose? {
        if (!ready) return null
        val gray = Mat(height, width, CvType.CV_8UC1).apply { put(0, 0, luma, 0, width * height) }
        val corners = ArrayList<Mat>()
        val ids = Mat()
        // Full-resolution photos are searched at ~2000 px wide (much faster), then the corners
        // are refined on the full image.
        val scale = if (width > DETECTION_WIDTH) DETECTION_WIDTH.toDouble() / width else 1.0
        val small = if (scale < 1.0) Mat().also { Imgproc.resize(gray, it, Size(), scale, scale, Imgproc.INTER_AREA) } else gray
        try {
            detector.detectMarkers(small, corners, ids)
            val objectPoints = ArrayList<Point3>()
            val imagePoints = ArrayList<Point>()
            val detected = (0 until ids.rows()).map { ids.get(it, 0)[0].toInt() }
            val v1Count = detected.count { it in MARKER_CENTERS_M.indices }
            val a4Count = detected.count { a4.owns(it) }
            val a3Count = detected.count { a3.owns(it) }
            // The sheet with most markers seen; a stray look-alike from another sheet is ignored.
            val board = when {
                a3Count > 0 && a3Count >= a4Count && a3Count >= v1Count -> a3
                a4Count > 0 && a4Count >= v1Count -> a4
                else -> null
            }
            val layout = board?.layout ?: 1
            var cornerCount = 0
            for (k in detected.indices) {
                val id = detected[k]
                val obj = if (board == null) { if (id in MARKER_CENTERS_M.indices) markerCorners(id) else null } else board.markerCorners[id]
                if (obj == null) continue
                objectPoints += obj
                val c = corners[k]
                for (j in 0 until 4) {
                    val p = c.get(0, j)
                    imagePoints += Point(p[0] / scale, p[1] / scale)
                }
            }
            val markerCount = objectPoints.size / 4
            if (markerCount < (if (board != null) MIN_MARKERS_V2 else MIN_MARKERS)) return null
            if (board != null) {
                val charucoCorners = Mat()
                val charucoIds = Mat()
                try {
                    board.detector.detectBoard(small, charucoCorners, charucoIds, corners, ids)
                    for (k in 0 until charucoIds.rows()) {
                        val id = charucoIds.get(k, 0)[0].toInt()
                        if (id !in board.usable) continue
                        val p = charucoCorners.get(k, 0)
                        objectPoints += board.chessCorners[id]
                        imagePoints += Point(p[0] / scale, p[1] / scale)
                        cornerCount++
                    }
                } finally {
                    charucoCorners.release()
                    charucoIds.release()
                }
            }
            if (scale < 1.0 && imagePoints.isNotEmpty()) {
                val refined = MatOfPoint2f(*imagePoints.toTypedArray())
                Imgproc.cornerSubPix(
                    gray, refined, Size(7.0, 7.0), Size(-1.0, -1.0),
                    TermCriteria(TermCriteria.EPS + TermCriteria.COUNT, 30, 0.01),
                )
                val r = refined.toArray()
                imagePoints.indices.forEach { imagePoints[it] = r[it] }
            }

            val obj = MatOfPoint3f(*objectPoints.toTypedArray())
            val img = MatOfPoint2f(*imagePoints.toTypedArray())
            val k = Mat(3, 3, CvType.CV_64F).apply {
                put(0, 0, fx.toDouble(), 0.0, cx.toDouble(), 0.0, fy.toDouble(), cy.toDouble(), 0.0, 0.0, 1.0)
            }
            val dist = MatOfDouble()
            val rvec = Mat()
            val tvec = Mat()
            if (!Calib3d.solvePnP(obj, img, k, dist, rvec, tvec, false, Calib3d.SOLVEPNP_SQPNP)) return null
            Calib3d.solvePnP(obj, img, k, dist, rvec, tvec, true, Calib3d.SOLVEPNP_ITERATIVE)

            val projected = MatOfPoint2f()
            Calib3d.projectPoints(obj, rvec, tvec, k, dist, projected)
            val p = projected.toArray()
            val rms = sqrt(imagePoints.indices.sumOf { i ->
                val dx = p[i].x - imagePoints[i].x
                val dy = p[i].y - imagePoints[i].y
                dx * dx + dy * dy
            } / imagePoints.size)
            val rmsLimit = (if (board != null) MAX_RMS_PX_V2 else MAX_RMS_PX) * max(1.0, width / 1920.0)
            if (rms > rmsLimit) return null

            val r = Mat()
            Calib3d.Rodrigues(rvec, r)
            return SheetPose(toCameraToSheet(r, tvec), markerCount, rms, layout, cornerCount)
        } catch (e: Exception) {
            Log.w(TAG, "Sheet detection failed", e)
            return null
        } finally {
            gray.release()
            if (small !== gray) small.release()
            ids.release()
            corners.forEach { it.release() }
        }
    }

    private fun markerCorners(id: Int): List<Point3> {
        val (x, z) = MARKER_CENTERS_M[id]
        val h = MARKER_SIZE_M / 2
        // ArUco corner order: top-left, top-right, bottom-right, bottom-left of the printed marker.
        return listOf(Point3(x - h, 0.0, z - h), Point3(x + h, 0.0, z - h), Point3(x + h, 0.0, z + h), Point3(x - h, 0.0, z + h))
    }

    /** OpenCV world→camera (R, t) to an OpenGL-convention camera→sheet pose. */
    private fun toCameraToSheet(r: Mat, t: Mat): Pose {
        val rr = Array(3) { i -> DoubleArray(3) { j -> r.get(i, j)[0] } }
        val tt = DoubleArray(3) { i -> t.get(i, 0)[0] }
        // Camera centre C = -Rᵀt; rotation = Rᵀ · diag(1, -1, -1) (OpenCV → OpenGL camera axes).
        val m = Array(3) { i -> DoubleArray(3) { j -> rr[j][i] * if (j == 0) 1.0 else -1.0 } }
        val c = FloatArray(3) { i -> (-(rr[0][i] * tt[0] + rr[1][i] * tt[1] + rr[2][i] * tt[2])).toFloat() }
        return Pose(c, quaternionOf(m))
    }

    /** Rotation matrix → quaternion (x, y, z, w). */
    fun quaternionOf(m: Array<DoubleArray>): FloatArray {
        val trace = m[0][0] + m[1][1] + m[2][2]
        val q = when {
            trace > 0 -> {
                val s = sqrt(trace + 1.0) * 2
                doubleArrayOf((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
            }
            m[0][0] > m[1][1] && m[0][0] > m[2][2] -> {
                val s = sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
                doubleArrayOf(0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
            }
            m[1][1] > m[2][2] -> {
                val s = sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
                doubleArrayOf((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
            }
            else -> {
                val s = sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
                doubleArrayOf((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)
            }
        }
        val n = sqrt(q.sumOf { it * it })
        return FloatArray(4) { (q[it] / n).toFloat() }
    }
}
