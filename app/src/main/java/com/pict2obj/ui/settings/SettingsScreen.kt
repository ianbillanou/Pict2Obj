package com.pict2obj.ui.settings

import androidx.activity.compose.BackHandler
import androidx.annotation.StringRes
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
import com.pict2obj.capture.SheetFormat
import com.pict2obj.settings.MeshGrid
import com.pict2obj.settings.MeshShape
import com.pict2obj.settings.ReconSettings
import com.pict2obj.settings.TextureQuality
import com.pict2obj.settings.TexturePainting

/** App settings: capture resolution, 3D object (texture, alignment, painting, grid, shape). Saved as soon as changed. */
@Composable
fun SettingsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    BackHandler(onBack = onBack)
    var highRes by remember { mutableStateOf(CaptureSettings.highResolution(context)) }
    var lockExposure by remember { mutableStateOf(CaptureSettings.lockExposure(context)) }
    var sheetFormat by remember { mutableStateOf(CaptureSettings.sheetFormat(context)) }
    var texture by remember { mutableStateOf(ReconSettings.textureQuality(context)) }
    var align by remember { mutableStateOf(ReconSettings.alignPhotos(context)) }
    var painting by remember { mutableStateOf(ReconSettings.painting(context)) }
    var grid by remember { mutableStateOf(ReconSettings.grid(context)) }
    var shape by remember { mutableStateOf(ReconSettings.shape(context)) }

    SettingsContent(
        highRes = highRes,
        onHighRes = {
            highRes = it
            CaptureSettings.setHighResolution(context, it)
        },
        lockExposure = lockExposure,
        onLockExposure = {
            lockExposure = it
            CaptureSettings.setLockExposure(context, it)
        },
        sheetFormat = sheetFormat,
        onSheetFormat = {
            sheetFormat = it
            CaptureSettings.setSheetFormat(context, it)
        },
        texture = texture,
        onTexture = {
            texture = it
            ReconSettings.setTextureQuality(context, it)
        },
        object3d = Object3dSettings(align, painting, grid, shape),
        onObject3d = {
            align = it.align
            painting = it.painting
            grid = it.grid
            shape = it.shape
            ReconSettings.setAlignPhotos(context, it.align)
            ReconSettings.setPainting(context, it.painting)
            ReconSettings.setGrid(context, it.grid)
            ReconSettings.setShape(context, it.shape)
        },
        onBack = onBack,
    )
}

@Composable
private fun SettingsContent(
    highRes: Boolean,
    onHighRes: (Boolean) -> Unit,
    lockExposure: Boolean,
    onLockExposure: (Boolean) -> Unit,
    sheetFormat: SheetFormat,
    onSheetFormat: (SheetFormat) -> Unit,
    texture: TextureQuality,
    onTexture: (TextureQuality) -> Unit,
    object3d: Object3dSettings,
    onObject3d: (Object3dSettings) -> Unit,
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
            SwitchRow(
                title = stringResource(R.string.settings_lock_exposure),
                hint = stringResource(if (highRes) R.string.settings_lock_exposure_hint else R.string.settings_lock_exposure_needs_high_res),
                checked = lockExposure,
                onChange = onLockExposure,
            )
            Choices(
                title = stringResource(R.string.settings_sheet_format),
                options = SheetFormat.entries.map { format ->
                    when (format) {
                        SheetFormat.A4 -> Choice(R.string.settings_sheet_a4, R.string.settings_sheet_a4_hint)
                        SheetFormat.A3 -> Choice(R.string.settings_sheet_a3, R.string.settings_sheet_a3_hint)
                    }
                },
                selected = sheetFormat.ordinal,
                onSelect = { onSheetFormat(SheetFormat.entries[it]) },
            )

            HorizontalDivider()
            SectionTitle(stringResource(R.string.settings_object))
            Choices(
                title = stringResource(R.string.settings_texture),
                options = TextureQuality.entries.map { quality ->
                    when (quality) {
                        TextureQuality.Standard -> Choice(R.string.settings_texture_standard, R.string.settings_texture_standard_hint)
                        TextureQuality.High -> Choice(R.string.settings_texture_high, R.string.settings_texture_high_hint)
                    }
                },
                selected = texture.ordinal,
                onSelect = { onTexture(TextureQuality.entries[it]) },
            )
            SwitchRow(
                title = stringResource(R.string.settings_align),
                hint = stringResource(R.string.settings_align_hint),
                checked = object3d.align,
                onChange = { onObject3d(object3d.copy(align = it)) },
            )
            Choices(
                title = stringResource(R.string.settings_painting),
                options = TexturePainting.entries.map { value ->
                    when (value) {
                        TexturePainting.BestPhoto -> Choice(R.string.settings_painting_best, R.string.settings_painting_best_hint)
                        TexturePainting.Blend -> Choice(R.string.settings_painting_blend, R.string.settings_painting_blend_hint)
                    }
                },
                selected = object3d.painting.ordinal,
                onSelect = { onObject3d(object3d.copy(painting = TexturePainting.entries[it])) },
            )
            Choices(
                title = stringResource(R.string.settings_grid),
                options = MeshGrid.entries.map { value ->
                    when (value) {
                        MeshGrid.Normal -> Choice(R.string.settings_grid_normal, R.string.settings_grid_normal_hint)
                        MeshGrid.Fine -> Choice(R.string.settings_grid_fine, R.string.settings_grid_fine_hint)
                        MeshGrid.VeryFine -> Choice(R.string.settings_grid_very_fine, R.string.settings_grid_very_fine_hint)
                    }
                },
                selected = object3d.grid.ordinal,
                onSelect = { onObject3d(object3d.copy(grid = MeshGrid.entries[it])) },
            )
            Choices(
                title = stringResource(R.string.settings_shape),
                options = MeshShape.entries.map { value ->
                    when (value) {
                        MeshShape.Silhouettes -> Choice(R.string.settings_shape_silhouettes, R.string.settings_shape_silhouettes_hint)
                        MeshShape.Hollows -> Choice(R.string.settings_shape_hollows, R.string.settings_shape_hollows_hint)
                    }
                },
                selected = object3d.shape.ordinal,
                onSelect = { onObject3d(object3d.copy(shape = MeshShape.entries[it])) },
            )
            Hint(stringResource(R.string.settings_texture_note))

            Spacer(Modifier.height(24.dp))
        }
    }
}

/** The 3D object's settings, grouped so the screen passes them as one value. */
private data class Object3dSettings(
    val align: Boolean,
    val painting: TexturePainting,
    val grid: MeshGrid,
    val shape: MeshShape,
)

private data class Choice(@StringRes val label: Int, @StringRes val hint: Int)

/** A titled group of radio buttons, one per [options] entry. */
@Composable
private fun Choices(title: String, options: List<Choice>, selected: Int, onSelect: (Int) -> Unit) {
    Text(title, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.padding(top = 8.dp))
    Column(Modifier.selectableGroup()) {
        options.forEachIndexed { index, choice ->
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .selectable(selected = index == selected, role = Role.RadioButton, onClick = { onSelect(index) })
                    .padding(vertical = 6.dp),
            ) {
                RadioButton(selected = index == selected, onClick = null)
                Column(Modifier.padding(start = 12.dp)) {
                    Text(stringResource(choice.label), style = MaterialTheme.typography.bodyMedium)
                    Hint(stringResource(choice.hint))
                }
            }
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
