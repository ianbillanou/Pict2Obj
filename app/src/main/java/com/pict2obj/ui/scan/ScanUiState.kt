package com.pict2obj.ui.scan

import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.ImageBitmap
import com.pict2obj.studio.StudioView

@Immutable
data class SpinFrame(val view: StudioView, val bitmap: ImageBitmap)

sealed interface StudioState {
    data object Loading : StudioState
    data object NotProcessed : StudioState
    data object DownloadingModel : StudioState
    data class Processing(val done: Int, val total: Int) : StudioState
    data class Ready(val frames: List<SpinFrame>) : StudioState
    data class Failed(val error: StudioError) : StudioState
}

enum class StudioError { ModelUnavailable, NothingFound, Unknown }

data class ScanUiState(
    val scanId: String,
    val studio: StudioState = StudioState.Loading,
    val isSharing: Boolean = false,
)
