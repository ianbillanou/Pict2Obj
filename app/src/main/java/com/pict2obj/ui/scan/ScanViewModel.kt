package com.pict2obj.ui.scan

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.runtime.Stable
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pict2obj.recon.NativeSplat
import com.pict2obj.recon.Reconstructor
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
    data class ShareModel(val ply: File, val image: File) : ScanEffect
}

@Stable
interface ScanActions {
    fun selectTab(tab: ScanTab)
    fun process()
    fun processSimplified()
    fun createModel()
    fun orbit(dxPx: Float, dyPx: Float)
    fun zoomBy(factor: Float)
    fun shareModel()
    fun shareOne(frame: SpinFrame)
    fun shareSet(first: SpinFrame, count: Int)
}

class ScanViewModel(application: Application, private val scanId: String) : AndroidViewModel(application), ScanActions {
    private val repository = ScanRepository(application)
    private val scanDir = repository.directory(scanId)
    private val modelFiles = SplatModelFiles.of(scanDir)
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
            renderRequests.receiveAsFlow().conflate().collectLatest { renderViewer() }
        }
        viewModelScope.launch {
            if (withContext(Dispatchers.IO) { modelFiles.exists }) openViewer()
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
        if (processing?.isActive == true || training?.isActive == true) return
        closeViewer()
        modelFiles.delete()
        _uiState.update { it.copy(model = ModelState.None, tab = ScanTab.Photos, modelFrame = null) }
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
                if (views.views.isEmpty()) setStudio(StudioState.Failed(StudioError.NothingFound)) else showViews(views)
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

    override fun createModel() {
        if (training?.isActive == true || processing?.isActive == true) return
        training = viewModelScope.launch {
            _uiState.update { it.copy(model = ModelState.Training(0, Reconstructor.ITERATIONS, 0, null), tab = ScanTab.Model3D) }
            try {
                var lastPreview: androidx.compose.ui.graphics.ImageBitmap? = null
                Reconstructor().reconstruct(scanDir) { p ->
                    p.preview?.let { lastPreview = it.asImageBitmap() }
                    _uiState.update { it.copy(model = ModelState.Training(p.iteration, p.total, p.elapsedMs, lastPreview)) }
                }
                openViewer()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Reconstruction failed", e)
                _uiState.update { it.copy(model = ModelState.Failed) }
            }
        }
    }

    override fun orbit(dxPx: Float, dyPx: Float) {
        azimuth -= dxPx * DEGREES_PER_PX
        elevation = (elevation + dyPx * DEGREES_PER_PX).coerceIn(-10f, 89f)
        renderRequests.trySend(Unit)
    }

    override fun zoomBy(factor: Float) {
        zoom = (zoom * factor).coerceIn(0.4f, 3f)
        renderRequests.trySend(Unit)
    }

    override fun shareModel() {
        if (_uiState.value.isSharing) return
        _uiState.update { it.copy(isSharing = true) }
        viewModelScope.launch {
            try {
                val image = withContext(Dispatchers.Default) { renderBitmap(SHARE_RENDER_SIZE) } ?: return@launch
                val files = withContext(Dispatchers.IO) {
                    val jpg = File(getApplication<Application>().cacheDir, "render.jpg")
                    jpg.outputStream().use { image.compress(Bitmap.CompressFormat.JPEG, 92, it) }
                    repository.copyForSharing(listOf(modelFiles.ply, jpg), prefix = scanId.removePrefix("scan_"))
                }
                _effects.send(ScanEffect.ShareModel(files[0], files[1]))
            } finally {
                _uiState.update { it.copy(isSharing = false) }
            }
        }
    }

    private suspend fun openViewer() {
        val opened = withContext(Dispatchers.IO) {
            val vp = modelFiles.readViewpoint() ?: return@withContext null
            NativeSplat.load(modelFiles.model)?.let { it to vp }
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
        _uiState.update { it.copy(model = ModelState.Ready, tab = ScanTab.Model3D) }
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
            views.views.mapNotNull { view ->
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
        private const val PREVIEW_SIZE = 512
        private const val VIEWER_SIZE = 512
        private const val SHARE_RENDER_SIZE = 1024
        private const val DEGREES_PER_PX = 0.35f
    }
}
