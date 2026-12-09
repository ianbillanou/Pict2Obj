package com.pict2obj.ui.home

import com.pict2obj.scans.ScanSummary

data class HomeUiState(
    val scans: List<ScanSummary> = emptyList(),
    val sharingScanId: String? = null,
    val importing: Boolean = false,
)
