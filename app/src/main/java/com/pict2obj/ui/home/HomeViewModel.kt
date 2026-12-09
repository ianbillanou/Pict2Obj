package com.pict2obj.ui.home

import android.app.Application
import android.content.ContentResolver
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pict2obj.scans.ScanImporter
import com.pict2obj.scans.ScanRepository
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import com.pict2obj.scans.ScanSummary
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

sealed interface HomeEffect {
    data class ShareZip(val file: File) : HomeEffect
    data class OpenSheet(val file: File) : HomeEffect
    data class Imported(val result: ScanImporter.Result) : HomeEffect
    /** [notAScan]: the file is not a Pict2Obj scan zip; otherwise reading or writing failed (e.g. storage full). */
    data class ImportFailed(val notAScan: Boolean) : HomeEffect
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

    fun importScan(uri: Uri) {
        if (_uiState.value.importing) return
        _uiState.update { it.copy(importing = true) }
        viewModelScope.launch {
            try {
                val resolver = getApplication<Application>().contentResolver
                val name = withContext(Dispatchers.IO) { displayName(resolver, uri) }
                val input = withContext(Dispatchers.IO) { resolver.openInputStream(uri) } ?: throw IOException("Cannot open $uri")
                val result = repository.importZip(input, name)
                refresh()
                _effects.send(HomeEffect.Imported(result))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Import failed", e)
                _effects.send(HomeEffect.ImportFailed(notAScan = e is ScanImporter.InvalidScanException))
            } finally {
                _uiState.update { it.copy(importing = false) }
            }
        }
    }

    private fun displayName(resolver: ContentResolver, uri: Uri): String? = runCatching {
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        }
    }.getOrNull()

    suspend fun thumbnail(scan: ScanSummary) = repository.thumbnail(scan)

    fun openMarkerSheet() {
        viewModelScope.launch {
            _effects.send(HomeEffect.OpenSheet(repository.markerSheetForSharing()))
        }
    }
}

private const val TAG = "HomeViewModel"
