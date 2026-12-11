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

/** One saved 3D object of the scan. [settings] describes how it was made (empty if imported). */
@Immutable
data class MeshObjectUi(val id: String, val createdMs: Long, val settings: String, val imported: Boolean)

sealed interface MeshState {
    data object None : MeshState
    data object Building : MeshState

    /**
     * [glb] is the selected object; [photos] its photo-mode data when that mode can be used
     * (null if it cannot: imported object, or cut-out redone since).
     */
    data class Ready(
        val glb: java.io.File,
        val photos: java.io.File?,
        val objects: List<MeshObjectUi>,
        val selectedId: String,
        val photoMode: Boolean,
        /** The object has photo data, but the cut-out was redone after it. */
        val photosOutdated: Boolean = false,
    ) : MeshState

    /** [detail]: the real error (exception class and message), shown under the generic text. */
    data class Failed(val detail: String) : MeshState
}

enum class ScanTab { Mesh, Photos }

data class ScanUiState(
    val scanId: String,
    val studio: StudioState = StudioState.Loading,
    val mesh: MeshState = MeshState.None,
    val tab: ScanTab = ScanTab.Photos,
    val isSharing: Boolean = false,
)
