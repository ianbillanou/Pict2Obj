package com.pict2obj.capture

import androidx.compose.runtime.Stable

@Stable
interface CaptureActions {
    fun onBoxChange(box: CaptureBox)
    fun onConfirmBox()
    fun onStartClosePass()
    fun onManualShot()
    fun onFinish()
}
