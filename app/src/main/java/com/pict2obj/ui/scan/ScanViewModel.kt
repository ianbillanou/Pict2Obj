package com.pict2obj.ui.scan

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.runtime.Stable
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pict2obj.mesh.MeshBuilder
import com.pict2obj.mesh.MeshFiles
import com.pict2obj.recon.NativeSplat
import com.pict2obj.recon.BrushTrainer
import com.pict2obj.settings.MeshShape
import com.pict2obj.settings.ReconSettings
import com.pict2obj.mesh.NativeMesh
import com.pict2obj.scans.DebugReport
import com.pict2obj.recon.Reconstructor
import com.pict2obj.recon.SplatQuality
import com.pict2obj.recon.SplatCamera
import com.pict2obj.recon.SplatModelFiles
import com.pict2obj.scans.ScanRepository
import com.pict2obj.studio.CutoutProcessor
import com.pict2obj.studio.CutoutProgress
import com.pict2obj.studio.ModelUnavailableException
import com.pict2obj.studio.StudioViews
import com.pict2obj.studio.nearest
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

sealed interface ScanEffect {
    data class ShareImages(val files: List<File>) : ScanEffect
    data class ShareFile(val file: File, val mimeType: String) : ScanEffect
}

@Stable
interface ScanActions {
    fun selectTab(tab: ScanTab)
    fun process()
    fun processSimplified()
    fun createMesh()
    fun shareMeshFile()
    fun shareImage(image: Bitmap)
    fun createModel()
    fun selectSplatQuality(quality: SplatQuality)
    fun orbit(dxPx: Float, dyPx: Float)
    fun zoomBy(factor: Float)
    fun shareModel()
    fun shareModelImage()
    fun shareOne(frame: SpinFrame)
    fun shareSet(first: SpinFrame, count: Int)
}

class ScanViewModel(application: Application, private val scanId: String) : AndroidViewModel(application), ScanActions {
    private val repository = ScanRepository(application)
    private val scanDir = repository.directory(scanId)
    private val modelFiles = SplatModelFiles.of(scanDir)
    private val meshFiles = MeshFiles.of(scanDir)
    private var meshJob: Job? = null
    private var processing: Job? = null
    private var training: Job? = null

    // Guards the native viewer: renders run on a worker thread, close() on the main thread.
    private val viewerLock = Any()
    private var viewer: NativeSplat? = null
    private var viewpoint: SplatModelFiles.Viewpoint? = null
    private var azimuth = 0f
    private var elevation = 20f
    private var zoom = 1f
    private val renderRequests = Channel<Unit>(Channel.CONFLATED)

    private val _uiState = MutableStateFlow(ScanUiState(scanId))
    val uiState: StateFlow<ScanUiState> = _uiState.asStateFlow()

    private val _effects = Channel<ScanEffect>(Channel.BUFFERED)
    val effects = _effects.receiveAsFlow()

    init {
        viewModelScope.launch(Dispatchers.Default) {
            if (BrushTrainer.usable(getApplication())) {
                _uiState.update { it.copy(splatQuality = SplatQuality.Normal) }
            } else if (BrushTrainer.available && ReconSettings.gpuSplat(getApplication())) {
                DebugReport.event(scanDir, "Splat GPU: turned off, the app stopped during an earlier GPU training")
            }
        }
        viewModelScope.launch(Dispatchers.Default) {
            renderRequests.receiveAsFlow().conflate().collectLatest { renderViewer() }
        }
        viewModelScope.launch {
            if (withContext(Dispatchers.IO) { modelFiles.exists }) openViewer(selectTab = false)
            if (withContext(Dispatchers.IO) { meshFiles.exists }) {
                _uiState.update { it.copy(mesh = MeshState.Ready(meshFiles.glb), tab = ScanTab.Mesh) }
            }
        }
        viewModelScope.launch {
            val existing = withContext(Dispatchers.IO) { StudioViews.readOrNull(scanDir) }
            if (existing != null && existing.views.isNotEmpty()) {
                showViews(existing)
            } else {
                setStudio(StudioState.NotProcessed)
            }
        }
    }

    override fun selectTab(tab: ScanTab) = _uiState.update { it.copy(tab = tab) }

    override fun process() = startCutout(simplified = false)

    override fun processSimplified() = startCutout(simplified = true)

    private fun startCutout(simplified: Boolean) {
        if (processing?.isActive == true || training?.isActive == true || meshJob?.isActive == true) return
        closeViewer()
        modelFiles.delete()
        meshFiles.delete()
        _uiState.update {
            it.copy(model = ModelState.None, mesh = MeshState.None, tab = ScanTab.Photos, modelFrame = null)
        }
        processing = viewModelScope.launch {
            val processor = CutoutProcessor(getApplication())
            try {
                setStudio(StudioState.Processing(0, 0))
                val views = processor.process(scanDir, simplified) { progress ->
                    setStudio(
                        when (progress) {
                            is CutoutProgress.DownloadingModel -> StudioState.DownloadingModel(progress.percent)
                            is CutoutProgress.Frame -> StudioState.Processing(progress.done, progress.total)
                        },
                    )
                }
                if (views.views.isEmpty()) {
                    setStudio(StudioState.Failed(StudioError.NothingFound))
                } else {
                    showViews(views)
                    selectTab(ScanTab.Mesh)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: com.google.mlkit.common.MlKitException) {
                Log.w(TAG, "Segmentation failed", e)
                setStudio(StudioState.Failed(StudioError.ModelUnavailable))
            } catch (e: ModelUnavailableException) {
                Log.w(TAG, "Segmentation model unavailable", e)
                setStudio(StudioState.Failed(StudioError.ModelUnavailable))
            } catch (e: Exception) {
                Log.e(TAG, "Cut-out failed", e)
                setStudio(StudioState.Failed(StudioError.Unknown))
            } finally {
                processor.close()
            }
        }
    }

    override fun createMesh() {
        if (meshJob?.isActive == true || processing?.isActive == true) return
        meshJob = viewModelScope.launch {
            _uiState.update { it.copy(mesh = MeshState.Building, tab = ScanTab.Mesh) }
            try {
                val started = System.currentTimeMillis()
                DebugReport.event(scanDir, "3D object: start")
                val app = getApplication<Application>()
                val texture = ReconSettings.textureQuality(app)
                val painting = ReconSettings.painting(app)
                val grid = ReconSettings.grid(app)
                val align = ReconSettings.alignPhotos(app)
                val wantsSplat = ReconSettings.shape(app) == MeshShape.Splat
                val splat = modelFiles.ply.takeIf { wantsSplat && it.isFile }
                DebugReport.event(
                    scanDir,
                    "3D object: texture $texture, painting $painting, grid $grid, align $align, " +
                        "shape ${if (splat != null) "splat" else if (wantsSplat) "hull (no splat yet)" else "hull"}",
                )
                val options = NativeMesh.MeshOptions(
                    resolution = grid.resolution,
                    alignPasses = if (align) ALIGN_PASSES else 0,
                    sharpness = painting.sharpness,
                )
                val glb = MeshBuilder().build(scanDir, texture, options, splat)
                DebugReport.event(scanDir, "3D object: done in ${System.currentTimeMillis() - started} ms, ${glb.length() / 1024} KB")
                _uiState.update { it.copy(mesh = MeshState.Ready(glb)) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                // Throwable: a native-library problem must not close the app.
                Log.e(TAG, "Mesh failed", e)
                DebugReport.error(scanDir, "3D object: failed", e)
                _uiState.update { it.copy(mesh = MeshState.Failed) }
            }
        }
    }

    override fun shareMeshFile() {
        val glb = (uiState.value.mesh as? MeshState.Ready)?.glb ?: return
        shareFiles { listOf(glb) to "model/gltf-binary" }
    }

    override fun shareImage(image: Bitmap) {
        shareFiles {
            val jpg = File(getApplication<Application>().cacheDir, "vue3d.jpg")
            jpg.outputStream().use { image.compress(Bitmap.CompressFormat.JPEG, 92, it) }
            listOf(jpg) to "image/jpeg"
        }
    }

    /** [prepare] runs on the IO dispatcher and returns the files and their MIME type. */
    private fun shareFiles(prepare: () -> Pair<List<File>, String>) {
        if (_uiState.value.isSharing) return
        _uiState.update { it.copy(isSharing = true) }
        viewModelScope.launch {
            try {
                val (files, mime) = withContext(Dispatchers.IO) {
                    val (sources, type) = prepare()
                    repository.copyForSharing(sources, prefix = scanId.removePrefix("scan_")) to type
                }
                if (files.size == 1 && mime != "image/jpeg") {
                    _effects.send(ScanEffect.ShareFile(files[0], mime))
                } else {
                    _effects.send(ScanEffect.ShareImages(files))
                }
            } finally {
                _uiState.update { it.copy(isSharing = false) }
            }
        }
    }

    override fun selectSplatQuality(quality: SplatQuality) = _uiState.update { it.copy(splatQuality = quality) }

    override fun createModel() {
        if (training?.isActive == true || processing?.isActive == true) return
        val quality = _uiState.value.splatQuality
        training = viewModelScope.launch {
            closeViewer()
            _uiState.update { it.copy(model = ModelState.Training(0, 1, 0, null), tab = ScanTab.Splat, modelFrame = null) }
            try {
                var lastPreview: androidx.compose.ui.graphics.ImageBitmap? = null
                val onProgress: (com.pict2obj.recon.TrainingProgress) -> Unit = { p ->
                    p.preview?.let { lastPreview = it.asImageBitmap() }
                    _uiState.update { it.copy(model = ModelState.Training(p.iteration, p.total, p.elapsedMs, lastPreview)) }
                }
                val started = System.currentTimeMillis()
                DebugReport.event(scanDir, "Splat: start, quality=${quality ?: "CPU only"}")
                val onGpu = quality != null && try {
                    BrushTrainer(getApplication()).train(scanDir, quality, onProgress)
                    DebugReport.event(scanDir, "Splat GPU: done in ${System.currentTimeMillis() - started} ms")
                    true
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    Log.e(TAG, "GPU training failed, falling back to the CPU", e)
                    DebugReport.error(scanDir, "Splat GPU: failed, falling back to the CPU", e)
                    false
                }
                if (!onGpu) {
                    Reconstructor().reconstruct(scanDir, onProgress)
                    DebugReport.event(scanDir, "Splat CPU: done in ${System.currentTimeMillis() - started} ms")
                }
                openViewer()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                // Throwable: a native-library problem must not close the app.
                Log.e(TAG, "Reconstruction failed", e)
                DebugReport.error(scanDir, "Splat: failed", e)
                _uiState.update { it.copy(model = ModelState.Failed) }
            }
        }
    }

    override fun orbit(dxPx: Float, dyPx: Float) {
        azimuth -= dxPx * DEGREES_PER_PX
        elevation = (elevation + dyPx * DEGREES_PER_PX).coerceIn(3f, 89f) // never below the table: it was not photographed
        renderRequests.trySend(Unit)
    }

    override fun zoomBy(factor: Float) {
        zoom = (zoom * factor).coerceIn(0.4f, 3f)
        renderRequests.trySend(Unit)
    }

    override fun shareModel() = shareFiles { listOf(modelFiles.ply) to "application/octet-stream" }

    override fun shareModelImage() {
        viewModelScope.launch {
            val image = withContext(Dispatchers.Default) { renderBitmap(SHARE_RENDER_SIZE) } ?: return@launch
            shareImage(image)
        }
    }

    private suspend fun openViewer(selectTab: Boolean = true) {
        val opened = withContext(Dispatchers.IO) {
            val vp = modelFiles.readViewpoint() ?: return@withContext null
            NativeSplat.load(modelFiles.viewerModel)?.let { it to vp }
        }
        if (opened == null) {
            _uiState.update { it.copy(model = ModelState.Failed) }
            return
        }
        synchronized(viewerLock) {
            viewer?.close()
            viewer = opened.first
            viewpoint = opened.second
        }
        azimuth = opened.second.azimuthDeg
        elevation = opened.second.elevationDeg
        zoom = 1f
        _uiState.update { it.copy(model = ModelState.Ready, tab = if (selectTab) ScanTab.Splat else it.tab) }
        renderRequests.trySend(Unit)
    }

    private fun renderViewer() {
        val bitmap = renderBitmap(VIEWER_SIZE) ?: return
        _uiState.update { it.copy(modelFrame = bitmap.asImageBitmap()) }
    }

    private fun renderBitmap(size: Int): Bitmap? = synchronized(viewerLock) {
        val splat = viewer ?: return null
        val vp = viewpoint ?: return null
        val pixels = IntArray(size * size)
        splat.render(SplatCamera.orbit(vp.target, azimuth, elevation, vp.distance / zoom, size), pixels)
        Bitmap.createBitmap(pixels, size, size, Bitmap.Config.ARGB_8888)
    }

    private fun closeViewer() = synchronized(viewerLock) {
        viewer?.close()
        viewer = null
    }

    override fun onCleared() {
        closeViewer()
    }

    /** Shares [count] white-background photos evenly spread around the object, starting at [first]. */
    override fun shareSet(first: SpinFrame, count: Int) {
        val frames = (_uiState.value.studio as? StudioState.Ready)?.frames ?: return
        val views = frames.map { it.view }
        val picked = (0 until count)
            .map { k -> views.nearest(first.view.azimuthDeg + k * 360f / count, first.view.elevationDeg) }
            .distinct()
            .map { frames[it] }
        share(picked)
    }

    override fun shareOne(frame: SpinFrame) = share(listOf(frame))

    private fun share(frames: List<SpinFrame>) {
        if (_uiState.value.isSharing) return
        _uiState.update { it.copy(isSharing = true) }
        viewModelScope.launch {
            try {
                val files = withContext(Dispatchers.IO) {
                    repository.copyForSharing(
                        frames.map { File(StudioViews.directory(scanDir), it.view.image) },
                        prefix = scanId.removePrefix("scan_"),
                    )
                }
                _effects.send(ScanEffect.ShareImages(files))
            } finally {
                _uiState.update { it.copy(isSharing = false) }
            }
        }
    }

    private suspend fun showViews(views: StudioViews) {
        setStudio(StudioState.Loading)
        val dir = StudioViews.directory(scanDir)
        val frames = withContext(Dispatchers.IO) {
            views.overviews.mapNotNull { view ->
                val options = BitmapFactory.Options().apply {
                    inSampleSize = (views.size / PREVIEW_SIZE).coerceAtLeast(1)
                    inPreferredConfig = android.graphics.Bitmap.Config.RGB_565
                }
                BitmapFactory.decodeFile(File(dir, view.image).path, options)
                    ?.let { SpinFrame(view, it.asImageBitmap()) }
            }
        }
        setStudio(if (frames.isEmpty()) StudioState.NotProcessed else StudioState.Ready(frames))
    }

    private fun setStudio(state: StudioState) = _uiState.update { it.copy(studio = state) }

    companion object {
        private const val TAG = "ScanViewModel"
        private const val ALIGN_PASSES = 3
        private const val PREVIEW_SIZE = 512
        private const val VIEWER_SIZE = 512
        private const val SHARE_RENDER_SIZE = 1024
        private const val DEGREES_PER_PX = 0.35f
    }
}
