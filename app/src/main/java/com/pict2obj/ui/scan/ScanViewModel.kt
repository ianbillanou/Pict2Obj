package com.pict2obj.ui.scan

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.runtime.Stable
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pict2obj.R
import com.pict2obj.mesh.MeshBuilder
import com.pict2obj.mesh.MeshLibrary
import com.pict2obj.settings.MeshGrid
import com.pict2obj.settings.MeshShape
import com.pict2obj.settings.ReconSettings
import com.pict2obj.settings.TexturePainting
import com.pict2obj.settings.TextureQuality
import com.pict2obj.mesh.NativeMesh
import com.pict2obj.scans.DebugReport
import com.pict2obj.scans.ScanRepository
import com.pict2obj.studio.CutoutProcessor
import com.pict2obj.studio.CutoutProgress
import com.pict2obj.studio.ModelUnavailableException
import com.pict2obj.studio.StudioViews
import com.pict2obj.studio.nearest
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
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
    fun selectObject(id: String)
    fun deleteObject(id: String)
    fun setPhotoMode(enabled: Boolean)
    fun shareMeshFile()
    fun shareImage(image: Bitmap)
    fun shareVideo(video: File)
    /** Where the 360° video is recorded before sharing. */
    fun spinVideoFile(): File
    fun shareOne(frame: SpinFrame)
    fun shareSet(first: SpinFrame, count: Int)
}

class ScanViewModel(application: Application, private val scanId: String) : AndroidViewModel(application), ScanActions {
    private val repository = ScanRepository(application)
    private val scanDir = repository.directory(scanId)
    private val library = MeshLibrary(scanDir)
    /** Photo mode chosen by the user (used when the object allows it). */
    private var wantPhotoMode = true
    private var meshJob: Job? = null
    private var processing: Job? = null

    private val _uiState = MutableStateFlow(ScanUiState(scanId))
    val uiState: StateFlow<ScanUiState> = _uiState.asStateFlow()

    private val _effects = Channel<ScanEffect>(Channel.BUFFERED)
    val effects = _effects.receiveAsFlow()

    init {
        viewModelScope.launch {
            val ready = withContext(Dispatchers.IO) {
                runCatching { library.syncCurrent() }.onFailure { Log.w(TAG, "Saved objects unreadable", it) }
                readyState()
            }
            if (ready != null) _uiState.update { it.copy(mesh = ready, tab = ScanTab.Mesh) }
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
        if (processing?.isActive == true || meshJob?.isActive == true) return
        // Saved 3D objects are kept; their photo mode no longer matches the new cut-out views.
        _uiState.update { it.copy(tab = ScanTab.Photos) }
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
                    refreshMesh()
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
                val shape = ReconSettings.shape(app)
                DebugReport.event(scanDir, "3D object: texture $texture, painting $painting, grid $grid, align $align, shape $shape")
                val options = NativeMesh.MeshOptions(
                    resolution = grid.resolution,
                    alignPasses = if (align) ALIGN_PASSES else 0,
                    sharpness = painting.sharpness,
                    hollows = shape == MeshShape.Hollows,
                )
                // Each run is saved as a new object: earlier ones are kept.
                val dir = withContext(Dispatchers.IO) { library.newDirectory() }
                try {
                    val glb = MeshBuilder().build(scanDir, dir, texture, options)
                    DebugReport.event(scanDir, "3D object: done in ${System.currentTimeMillis() - started} ms, ${glb.length() / 1024} KB")
                    withContext(Dispatchers.IO) {
                        library.writeInfo(
                            dir,
                            settings = settingsLabel(texture, painting, grid, align, shape),
                            imported = false,
                            studioStamp = MeshLibrary.studioStamp(StudioViews.indexFile(scanDir)),
                        )
                        library.list().firstOrNull { it.directory == dir }?.let(library::select)
                    }
                } catch (e: Throwable) {
                    withContext(Dispatchers.IO + NonCancellable) { dir.deleteRecursively() }
                    throw e
                }
                refreshMesh()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                // Throwable: a native-library problem must not close the app.
                Log.e(TAG, "Mesh failed", e)
                DebugReport.error(scanDir, "3D object: failed", e)
                val detail = "${e.javaClass.simpleName}: ${e.message.orEmpty()}".take(MAX_ERROR_CHARS)
                _uiState.update { it.copy(mesh = MeshState.Failed(detail)) }
            }
        }
    }

    override fun selectObject(id: String) {
        if (meshJob?.isActive == true) return
        meshJob = viewModelScope.launch {
            withContext(Dispatchers.IO) {
                library.list().firstOrNull { it.id == id }?.let { runCatching { library.select(it) } }
            }
            refreshMesh()
        }
    }

    override fun deleteObject(id: String) {
        if (meshJob?.isActive == true) return
        meshJob = viewModelScope.launch {
            withContext(Dispatchers.IO) {
                library.list().firstOrNull { it.id == id }?.let { runCatching { library.delete(it) } }
            }
            DebugReport.event(scanDir, "3D object: deleted $id")
            refreshMesh()
        }
    }

    override fun setPhotoMode(enabled: Boolean) {
        wantPhotoMode = enabled
        _uiState.update { state ->
            val mesh = state.mesh as? MeshState.Ready ?: return@update state
            state.copy(mesh = mesh.copy(photoMode = enabled && mesh.photos != null))
        }
    }

    private suspend fun refreshMesh() {
        val ready = withContext(Dispatchers.IO) { readyState() }
        _uiState.update { it.copy(mesh = ready ?: MeshState.None) }
    }

    /** The saved objects and the selected one, or null when there is none. IO thread. */
    private fun readyState(): MeshState.Ready? {
        val entries = library.list()
        val selected = entries.firstOrNull { it.id == library.selectedId() } ?: entries.firstOrNull() ?: return null
        if (!library.current.isFile) runCatching { library.select(selected) }
        val stamp = MeshLibrary.studioStamp(StudioViews.indexFile(scanDir))
        val hasPhotos = selected.photos.isFile
        val usable = hasPhotos && selected.studioStamp != null && selected.studioStamp == stamp
        return MeshState.Ready(
            glb = selected.glb,
            photos = selected.photos.takeIf { usable },
            objects = entries.map { MeshObjectUi(it.id, it.createdMs, it.settings, it.imported) },
            selectedId = selected.id,
            photoMode = usable && wantPhotoMode,
            photosOutdated = hasPhotos && !usable,
        )
    }

    private fun settingsLabel(
        texture: TextureQuality,
        painting: TexturePainting,
        grid: MeshGrid,
        align: Boolean,
        shape: MeshShape,
    ): String {
        val app = getApplication<Application>()
        val parts = listOf(
            app.getString(
                when (texture) {
                    TextureQuality.Standard -> R.string.object_texture_standard
                    TextureQuality.High -> R.string.object_texture_high
                },
            ),
            app.getString(
                when (grid) {
                    MeshGrid.Normal -> R.string.object_grid_normal
                    MeshGrid.Fine -> R.string.object_grid_fine
                    MeshGrid.VeryFine -> R.string.object_grid_very_fine
                },
            ),
            app.getString(
                when (painting) {
                    TexturePainting.Blend -> R.string.object_painting_blend
                    TexturePainting.BestPhoto -> R.string.object_painting_best
                },
            ),
        ) + (if (shape == MeshShape.Hollows) listOf(app.getString(R.string.object_shape_hollows)) else emptyList()) +
            (if (align) emptyList() else listOf(app.getString(R.string.object_no_align)))
        return parts.joinToString(", ")
    }

    override fun shareMeshFile() {
        val glb = (uiState.value.mesh as? MeshState.Ready)?.glb ?: return
        shareFiles { listOf(glb) to "model/gltf-binary" }
    }

    override fun spinVideoFile(): File = File(getApplication<Application>().cacheDir, "video360.mp4")

    override fun shareVideo(video: File) {
        DebugReport.event(scanDir, "360 video: ${video.length() / 1024} KB")
        shareFiles { listOf(video) to "video/mp4" }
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
        private const val MAX_ERROR_CHARS = 300
    }
}
