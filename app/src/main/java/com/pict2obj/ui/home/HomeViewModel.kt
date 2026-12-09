package com.pict2obj.ui.home

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pict2obj.scans.ScanRepository
import com.pict2obj.scans.ScanSummary
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

sealed interface HomeEffect {
    data class ShareZip(val file: File) : HomeEffect
    data class OpenSheet(val file: File) : HomeEffect
}

class HomeViewModel(application: Application) : AndroidViewModel(application) {
    private val repository = ScanRepository(application)

    private val _uiState = MutableStateFlow(HomeUiState())
    val uiState: StateFlow<HomeUiState> = _uiState.asStateFlow()

    private val _effects = Channel<HomeEffect>(Channel.BUFFERED)
    val effects = _effects.receiveAsFlow()

    fun refresh() {
        viewModelScope.launch {
            val scans = repository.list()
            _uiState.update { it.copy(scans = scans) }
        }
    }

    fun delete(scan: ScanSummary) {
        viewModelScope.launch {
            repository.delete(scan)
            refresh()
        }
    }

    fun share(scan: ScanSummary) {
        if (_uiState.value.sharingScanId != null) return
        _uiState.update { it.copy(sharingScanId = scan.id) }
        viewModelScope.launch {
            try {
                _effects.send(HomeEffect.ShareZip(repository.zipForSharing(scan)))
            } finally {
                _uiState.update { it.copy(sharingScanId = null) }
            }
        }
    }

    suspend fun thumbnail(scan: ScanSummary) = repository.thumbnail(scan)

    fun openMarkerSheet() {
        viewModelScope.launch {
            _effects.send(HomeEffect.OpenSheet(repository.markerSheetForSharing()))
        }
    }
}
