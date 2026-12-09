package com.pict2obj.ui.settings

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.pict2obj.R
import com.pict2obj.capture.CaptureSettings
import com.pict2obj.recon.BrushTrainer
import com.pict2obj.settings.ReconSettings
import com.pict2obj.settings.TextureQuality

/** App settings: capture resolution, 3D object texture, splat on the GPU. Saved as soon as changed. */
@Composable
fun SettingsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    BackHandler(onBack = onBack)
    var highRes by remember { mutableStateOf(CaptureSettings.highResolution(context)) }
    var texture by remember { mutableStateOf(ReconSettings.textureQuality(context)) }
    var gpu by remember { mutableStateOf(ReconSettings.gpuSplat(context)) }
    val gpuAvailable = remember { BrushTrainer.available }

    SettingsContent(
        highRes = highRes,
        onHighRes = {
            highRes = it
            CaptureSettings.setHighResolution(context, it)
        },
        texture = texture,
        onTexture = {
            texture = it
            ReconSettings.setTextureQuality(context, it)
        },
        gpuAvailable = gpuAvailable,
        gpu = gpu,
        onGpu = {
            gpu = it
            ReconSettings.setGpuSplat(context, it)
            if (it) BrushTrainer.allowAgain(context)
        },
        onBack = onBack,
    )
}

@Composable
internal fun SettingsContent(
    highRes: Boolean,
    onHighRes: (Boolean) -> Unit,
    texture: TextureQuality,
    onTexture: (TextureQuality) -> Unit,
    gpuAvailable: Boolean,
    gpu: Boolean,
    onGpu: (Boolean) -> Unit,
    onBack: () -> Unit,
) {
    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            TextButton(onClick = onBack) { Text(stringResource(R.string.scan_back)) }
            Text(stringResource(R.string.settings_title), style = MaterialTheme.typography.headlineMedium)

            SectionTitle(stringResource(R.string.settings_capture))
            SwitchRow(
                title = stringResource(R.string.home_high_res),
                hint = stringResource(R.string.home_high_res_hint),
                checked = highRes,
                onChange = onHighRes,
            )

            HorizontalDivider()
            SectionTitle(stringResource(R.string.settings_object))
            Text(stringResource(R.string.settings_texture), style = MaterialTheme.typography.bodyLarge)
            Column(Modifier.selectableGroup()) {
                TextureQuality.entries.forEach { quality ->
                    val (label, hint) = when (quality) {
                        TextureQuality.Standard -> R.string.settings_texture_standard to R.string.settings_texture_standard_hint
                        TextureQuality.High -> R.string.settings_texture_high to R.string.settings_texture_high_hint
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .selectable(selected = texture == quality, role = Role.RadioButton, onClick = { onTexture(quality) })
                            .padding(vertical = 6.dp),
                    ) {
                        RadioButton(selected = texture == quality, onClick = null)
                        Column(Modifier.padding(start = 12.dp)) {
                            Text(stringResource(label), style = MaterialTheme.typography.bodyMedium)
                            Hint(stringResource(hint))
                        }
                    }
                }
            }
            Hint(stringResource(R.string.settings_texture_note))

            HorizontalDivider()
            SectionTitle(stringResource(R.string.settings_splat))
            if (gpuAvailable) {
                SwitchRow(
                    title = stringResource(R.string.settings_gpu),
                    hint = stringResource(R.string.settings_gpu_hint),
                    checked = gpu,
                    onChange = onGpu,
                )
            } else {
                Hint(stringResource(R.string.settings_gpu_missing))
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun SectionTitle(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.titleMedium,
        color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(top = 12.dp),
    )
}

@Composable
private fun Hint(text: String) {
    Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun SwitchRow(title: String, hint: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.bodyMedium)
            Hint(hint)
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}
