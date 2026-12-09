package com.pict2obj.manual

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.hasContentDescription
import androidx.test.core.app.ApplicationProvider
import com.pict2obj.ar.ArGuidance
import com.pict2obj.ar.ArPhotoState
import com.pict2obj.capture.BoxShape
import com.pict2obj.capture.CaptureActions
import com.pict2obj.capture.CaptureBox
import com.pict2obj.capture.CaptureEngineState
import com.pict2obj.capture.CapturePass
import com.pict2obj.capture.CapturePhase
import com.pict2obj.capture.CoverageModel
import com.pict2obj.capture.DistanceStatus
import com.pict2obj.capture.Guidance
import com.pict2obj.recon.SplatQuality
import com.pict2obj.scans.ScanRepository
import com.pict2obj.scans.ScanSummary
import com.pict2obj.settings.TextureQuality
import com.pict2obj.studio.StudioView
import com.pict2obj.ui.arphoto.ArOverlay
import com.pict2obj.ui.capture.CaptureOverlay
import com.pict2obj.ui.home.HomeContent
import com.pict2obj.ui.home.HomeUiState
import com.pict2obj.ui.scan.MeshState
import com.pict2obj.ui.scan.ModelState
import com.pict2obj.ui.scan.ScanActions
import com.pict2obj.ui.scan.ScanContent
import com.pict2obj.ui.scan.ScanTab
import com.pict2obj.ui.scan.ScanUiState
import com.pict2obj.ui.scan.SpinFrame
import com.pict2obj.ui.scan.StudioError
import com.pict2obj.ui.scan.StudioState
import com.pict2obj.ui.settings.SettingsContent
import com.pict2obj.ui.theme.Pict2ObjTheme
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File

/**
 * Not a test of behaviour: draws the app's real screens with sample data (photos from a real
 * scan) and saves them as PNG files for the user manual (docs/manual/screens). No phone needed.
 * The AR camera image is a real photo with the box / coverage drawn by tools/manual_overlay.py.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], qualifiers = "w412dp-h892dp-xxhdpi")
class ManualScreenshots {
    @get:Rule
    val compose = createComposeRule()

    private val outDir = File(System.getProperty("manualScreensDir") ?: "build/manual-screens").apply { mkdirs() }

    private fun shoot(name: String, content: @Composable () -> Unit) {
        compose.setContent { Pict2ObjTheme { content() } }
        compose.waitForIdle()
        save(name)
    }

    private fun save(name: String) {
        val bitmap = compose.onRoot().captureToImage().asAndroidBitmap()
        File(outDir, "$name.png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    private fun resource(path: String): Bitmap =
        javaClass.classLoader!!.getResourceAsStream("manual/$path").use { BitmapFactory.decodeStream(it) }

    @Composable
    private fun CameraBackground(name: String, overlay: @Composable () -> Unit) {
        Box(Modifier.fillMaxSize().background(Color.Black)) {
            Image(
                bitmap = resource(name).asImageBitmap(),
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize(),
            )
            overlay()
        }
    }

    private val noCapture = object : CaptureActions {
        override fun onBoxChange(box: CaptureBox) = Unit
        override fun onConfirmBox() = Unit
        override fun onStartClosePass() = Unit
        override fun onManualShot() = Unit
        override fun onFinish() = Unit
    }

    private val noScan = object : ScanActions {
        override fun selectTab(tab: ScanTab) = Unit
        override fun process() = Unit
        override fun processSimplified() = Unit
        override fun createMesh() = Unit
        override fun shareMeshFile() = Unit
        override fun shareImage(image: Bitmap) = Unit
        override fun createModel() = Unit
        override fun selectSplatQuality(quality: SplatQuality) = Unit
        override fun orbit(dxPx: Float, dyPx: Float) = Unit
        override fun zoomBy(factor: Float) = Unit
        override fun shareModel() = Unit
        override fun shareModelImage() = Unit
        override fun shareOne(frame: SpinFrame) = Unit
        override fun shareSet(first: SpinFrame, count: Int) = Unit
    }

    private val scanId = "scan_20261209_195459"
    private val sectors = CoverageModel().sectors

    // ---- Home and settings ----

    @Test
    fun home() {
        val dir = File("unused")
        val scans = listOf(
            ScanSummary(scanId, dir, 117, 0L),
            ScanSummary("scan_20261208_235854", dir, 52, 0L),
        )
        val thumbs = mapOf(scans[0].id to resource("thumb_flacon.jpg"), scans[1].id to resource("thumb_orange.jpg"))
        shoot("01_accueil") {
            HomeContent(
                uiState = HomeUiState(scans = scans),
                onNewScan = {}, onOpenSheet = {}, onOpenSettings = {}, onOpen = {}, onShare = {}, onDelete = {},
                loadThumbnail = { thumbs[it.id] },
            )
        }
    }

    @Test
    fun homeEmpty() = shoot("01b_accueil_vide") {
        HomeContent(
            uiState = HomeUiState(),
            onNewScan = {}, onOpenSheet = {}, onOpenSettings = {}, onOpen = {}, onShare = {}, onDelete = {},
            loadThumbnail = { null },
        )
    }

    @Test
    fun settings() = shoot("02_parametres") {
        SettingsContent(
            highRes = true, onHighRes = {},
            texture = TextureQuality.Standard, onTexture = {},
            gpuAvailable = true, gpu = true, onGpu = {},
            onBack = {},
        )
    }

    // ---- Capture ----

    private val objectBox = CaptureBox(width = 0.09f, depth = 0.09f, height = 0.13f, yawDeg = 35f)

    @Test
    fun captureFindSurface() = shoot("03_capture_recherche_table") {
        CameraBackground("bg_plain.jpg") {
            CaptureOverlay(CaptureEngineState(guidance = Guidance.MoveToFindSurface), sectors, noCapture, onExit = {})
        }
    }

    @Test
    fun captureBoxCuboid() = shoot("04_capture_boite_pave") {
        CameraBackground("bg_place_cuboid.jpg") {
            CaptureOverlay(
                CaptureEngineState(
                    guidance = Guidance.AdjustBoxOnSheet,
                    boxPlaced = true,
                    box = objectBox,
                    sheetVisible = true,
                    boxOnSheet = true,
                ),
                sectors, noCapture, onExit = {},
            )
        }
    }

    @Test
    fun captureBoxDome() = shoot("05_capture_boite_demi_sphere") {
        CameraBackground("bg_place_dome.jpg") {
            CaptureOverlay(
                CaptureEngineState(
                    guidance = Guidance.AdjustBoxOnSheet,
                    boxPlaced = true,
                    box = objectBox.asDome(0.065f),
                    sheetVisible = true,
                    boxOnSheet = true,
                ),
                sectors, noCapture, onExit = {},
            )
        }
    }

    @Test
    fun captureOverview() {
        // Same sectors as in the drawn background (tools/manual_overlay.py, frames 0-15 of the flacon scan).
        val filledIndices = setOf(3, 4, 5, 6, 9, 13, 14, 15, 16, 17, 18, 20, 22)
        val coverage = sectors.indices.map { it in filledIndices }
        shoot("06_capture_tour_ensemble") {
            CameraBackground("bg_overview.jpg") {
                CaptureOverlay(
                    CaptureEngineState(
                        phase = CapturePhase.Capturing,
                        guidance = Guidance.MoveToEmptySpot,
                        boxPlaced = true,
                        box = objectBox,
                        photoCount = 16,
                        filledSectors = coverage.count { it },
                        totalSectors = sectors.size,
                        sheetPhotoCount = 16,
                        coverage = coverage,
                        currentSector = 13,
                        cameraAzimuthDeg = 70f,
                        pass = CapturePass.Overview,
                    ),
                    sectors, noCapture, onExit = {},
                )
            }
        }
    }

    @Test
    fun captureClose() = shoot("07_capture_photos_de_pres") {
        CameraBackground("bg_close.jpg") {
            CaptureOverlay(
                CaptureEngineState(
                    phase = CapturePhase.Capturing,
                    guidance = Guidance.MoveToUncovered,
                    boxPlaced = true,
                    box = objectBox,
                    photoCount = 84,
                    sheetPhotoCount = 71,
                    pass = CapturePass.Close,
                    distanceStatus = DistanceStatus.Good,
                    distanceCm = 32,
                    goodDistanceCm = 19..36,
                    surfaceProgress = 0.56f,
                    targetArrowDeg = 200f,
                ),
                sectors, noCapture, onExit = {},
            )
        }
    }

    @Test
    fun captureCloseTooFar() = shoot("07b_capture_trop_loin") {
        CameraBackground("bg_close.jpg") {
            CaptureOverlay(
                CaptureEngineState(
                    phase = CapturePhase.Capturing,
                    guidance = Guidance.MoveCloserForDetail,
                    boxPlaced = true,
                    box = objectBox,
                    photoCount = 84,
                    sheetPhotoCount = 71,
                    pass = CapturePass.Close,
                    distanceStatus = DistanceStatus.TooFar,
                    distanceCm = 48,
                    goodDistanceCm = 19..36,
                    surfaceProgress = 0.56f,
                ),
                sectors, noCapture, onExit = {},
            )
        }
    }

    @Test
    fun captureFinished() = shoot("08_capture_terminee") {
        CameraBackground("bg_plain.jpg") {
            CaptureOverlay(
                CaptureEngineState(phase = CapturePhase.Finished, guidance = Guidance.Finished, photoCount = 117),
                sectors, noCapture, onExit = {},
            )
        }
    }

    // ---- Object page ----

    private fun spinFrames(): List<SpinFrame> =
        javaClass.classLoader!!.getResourceAsStream("manual/studio/views.txt").bufferedReader().readLines()
            .filter { it.isNotBlank() }
            .mapIndexed { i, line ->
                val (image, azimuth, elevation) = line.split(" ")
                SpinFrame(
                    StudioView(i, image, "", azimuth.toFloat(), elevation.toFloat(), FloatArray(9)),
                    resource("studio/$image").asImageBitmap(),
                )
            }

    private fun scanShot(name: String, state: ScanUiState) = shoot(name) {
        ScanContent(uiState = state, onBack = {}, onOpenArPhoto = {}, actions = noScan)
    }

    @Test
    fun scanNotProcessed() = scanShot("09_objet_detourage", ScanUiState(scanId, studio = StudioState.NotProcessed))

    @Test
    fun scanProcessing() = scanShot("10_objet_detourage_en_cours", ScanUiState(scanId, studio = StudioState.Processing(47, 117)))

    @Test
    fun scanFailedModel() = scanShot(
        "10b_objet_detourage_outil_absent",
        ScanUiState(scanId, studio = StudioState.Failed(StudioError.ModelUnavailable)),
    )

    @Test
    fun scanPhotos() = scanShot(
        "11_objet_photos_360",
        ScanUiState(scanId, studio = StudioState.Ready(spinFrames()), tab = ScanTab.Photos),
    )

    @Test
    fun scanMeshWithArMedia() {
        // A few real AR photos in the object's folder, so the AR section shows its thumbnails.
        val context = ApplicationProvider.getApplicationContext<android.content.Context>()
        val arDir = File(ScanRepository(context).directory(scanId), "ar").apply { mkdirs() }
        listOf("photo_20261209_220717.jpg", "photo_20261209_220724.jpg", "photo_20261209_220734.jpg").forEach { name ->
            javaClass.classLoader!!.getResourceAsStream("manual/ar/$name").use { input ->
                File(arDir, name).outputStream().use { input.copyTo(it) }
            }
        }
        compose.setContent {
            Pict2ObjTheme {
                ScanContent(
                    uiState = ScanUiState(scanId, studio = StudioState.Ready(spinFrames()), tab = ScanTab.Mesh, mesh = MeshState.None),
                    onBack = {}, onOpenArPhoto = {}, actions = noScan,
                )
            }
        }
        compose.waitUntil(timeoutMillis = 10_000) {
            compose.onAllNodes(hasContentDescription("photo_20261209_220734.jpg")).fetchSemanticsNodes().isNotEmpty()
        }
        compose.waitForIdle()
        save("12_objet_3d_et_photos_ar")
    }

    @Test
    fun scanSplat() = scanShot(
        "13_objet_splat",
        ScanUiState(scanId, studio = StudioState.Ready(spinFrames()), tab = ScanTab.Splat, splatQuality = SplatQuality.Normal),
    )

    @Test
    fun scanSplatTraining() {
        val preview = resource("studio/view_000.jpg").asImageBitmap()
        scanShot(
            "14_objet_splat_calcul",
            ScanUiState(
                scanId,
                studio = StudioState.Ready(spinFrames()),
                tab = ScanTab.Splat,
                splatQuality = SplatQuality.Normal,
                model = ModelState.Training(iteration = 2800, total = 7000, elapsedMs = 200_000, preview = preview),
            ),
        )
    }

    // ---- AR photo / video ----

    @Test
    fun arPlaced() = shoot("15_ar_photo") {
        CameraBackground("bg_ar.jpg") {
            ArOverlay(
                state = ArPhotoState(guidance = ArGuidance.Ready, placed = true, scalePercent = 100),
                demo = false, toast = null, onBack = {}, onResetScale = {}, onPhoto = {}, onVideo = {},
            )
        }
    }

    @Test
    fun arScaledRecording() = shoot("16_ar_video") {
        CameraBackground("bg_ar.jpg") {
            ArOverlay(
                state = ArPhotoState(guidance = ArGuidance.Ready, placed = true, scalePercent = 140, recording = true, recordingSeconds = 12),
                demo = false, toast = null, onBack = {}, onResetScale = {}, onPhoto = {}, onVideo = {},
            )
        }
    }

    @Test
    fun arTapToPlace() = shoot("15b_ar_poser") {
        CameraBackground("bg_plain.jpg") {
            ArOverlay(
                state = ArPhotoState(guidance = ArGuidance.TapToPlace),
                demo = false, toast = null, onBack = {}, onResetScale = {}, onPhoto = {}, onVideo = {},
            )
        }
    }
}
