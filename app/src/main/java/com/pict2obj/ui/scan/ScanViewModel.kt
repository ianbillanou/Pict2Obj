package com.pict2obj.ui.scan

import android.app.Application
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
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
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

sealed interface ScanEffect {
    data class ShareImages(val files: List<File>) : ScanEffect
}

class ScanViewModel(application: Application, private val scanId: String) : AndroidViewModel(application) {
    private val repository = ScanRepository(application)
    private val scanDir = repository.directory(scanId)
    private var processing: Job? = null

    private val _uiState = MutableStateFlow(ScanUiState(scanId))
    val uiState: StateFlow<ScanUiState> = _uiState.asStateFlow()

    private val _effects = Channel<ScanEffect>(Channel.BUFFERED)
    val effects = _effects.receiveAsFlow()

    init {
        viewModelScope.launch {
            val existing = withContext(Dispatchers.IO) { StudioViews.readOrNull(scanDir) }
            if (existing != null && existing.views.isNotEmpty()) {
                showViews(existing)
            } else {
                setStudio(StudioState.NotProcessed)
            }
        }
    }

    fun process() {
        if (processing?.isActive == true) return
        processing = viewModelScope.launch {
            val processor = CutoutProcessor(getApplication())
            try {
                setStudio(StudioState.Processing(0, 0))
                val views = processor.process(scanDir) { progress ->
                    setStudio(
                        when (progress) {
                            CutoutProgress.DownloadingModel -> StudioState.DownloadingModel
                            is CutoutProgress.Frame -> StudioState.Processing(progress.done, progress.total)
                        },
                    )
                }
                if (views.views.isEmpty()) setStudio(StudioState.Failed(StudioError.NothingFound)) else showViews(views)
            } catch (e: CancellationException) {
                throw e
            } catch (e: ModelUnavailableException) {
                setStudio(StudioState.Failed(StudioError.ModelUnavailable))
            } catch (e: Exception) {
                Log.e(TAG, "Cut-out failed", e)
                setStudio(StudioState.Failed(StudioError.Unknown))
            } finally {
                processor.close()
            }
        }
    }

    /** Shares [count] white-background photos evenly spread around the object, starting at [first]. */
    fun shareSet(first: SpinFrame, count: Int) {
        val frames = (_uiState.value.studio as? StudioState.Ready)?.frames ?: return
        val views = frames.map { it.view }
        val picked = (0 until count)
            .map { k -> views.nearest(first.view.azimuthDeg + k * 360f / count, first.view.elevationDeg) }
            .distinct()
            .map { frames[it] }
        share(picked)
    }

    fun shareOne(frame: SpinFrame) = share(listOf(frame))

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
    }
}
