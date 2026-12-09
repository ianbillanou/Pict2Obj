package com.pict2obj.ui.scan

import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.ImageBitmap
import com.pict2obj.recon.SplatQuality
import com.pict2obj.studio.StudioView

@Immutable
data class SpinFrame(val view: StudioView, val bitmap: ImageBitmap)

sealed interface StudioState {
    data object Loading : StudioState
    data object NotProcessed : StudioState
    data class DownloadingModel(val percent: Int?) : StudioState
    data class Processing(val done: Int, val total: Int) : StudioState
    data class Ready(val frames: List<SpinFrame>) : StudioState
    data class Failed(val error: StudioError) : StudioState
}

enum class StudioError { ModelUnavailable, NothingFound, Unknown }

sealed interface ModelState {
    data object None : ModelState
    data class Training(
        val iteration: Int,
        val total: Int,
        val elapsedMs: Long,
        val preview: ImageBitmap?,
    ) : ModelState {
        val remainingMs: Long? get() = if (iteration <= 0 || iteration < total / 20) null else elapsedMs * (total - iteration) / iteration
    }
    data object Ready : ModelState
    data object Failed : ModelState
}

sealed interface MeshState {
    data object None : MeshState
    data object Building : MeshState
    data class Ready(val glb: java.io.File) : MeshState
    data object Failed : MeshState
}

enum class ScanTab { Mesh, Splat, Photos }

data class ScanUiState(
    val scanId: String,
    val studio: StudioState = StudioState.Loading,
    val mesh: MeshState = MeshState.None,
    val model: ModelState = ModelState.None,
    val tab: ScanTab = ScanTab.Photos,
    val modelFrame: ImageBitmap? = null,
    val isSharing: Boolean = false,
    /** Null when the phone cannot train on its GPU: the CPU trainer is used, without choice. */
    val splatQuality: SplatQuality? = null,
)
