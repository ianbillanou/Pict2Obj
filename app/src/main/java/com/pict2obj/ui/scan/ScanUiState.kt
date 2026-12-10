package com.pict2obj.ui.scan

import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.ImageBitmap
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

sealed interface MeshState {
    data object None : MeshState
    data object Building : MeshState
    data class Ready(val glb: java.io.File) : MeshState
    data object Failed : MeshState
}

enum class ScanTab { Mesh, Photos }

data class ScanUiState(
    val scanId: String,
    val studio: StudioState = StudioState.Loading,
    val mesh: MeshState = MeshState.None,
    val tab: ScanTab = ScanTab.Photos,
    val isSharing: Boolean = false,
)
