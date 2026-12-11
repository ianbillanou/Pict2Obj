package com.pict2obj.ui.home

import android.net.Uri
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.getAndUpdate

/** A file shared to Pict2Obj, waiting for the home screen to import it. */
object IncomingImport {
    private val _pending = MutableStateFlow<Uri?>(null)
    val pending: StateFlow<Uri?> = _pending.asStateFlow()

    fun offer(uri: Uri) {
        _pending.value = uri
    }

    /** Takes the pending file, if any (only once). */
    fun take(): Uri? = _pending.getAndUpdate { null }
}
