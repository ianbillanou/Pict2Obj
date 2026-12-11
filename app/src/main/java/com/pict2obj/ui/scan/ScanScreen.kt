package com.pict2obj.ui.scan

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.pict2obj.R
import com.pict2obj.mesh.MeshViewer
import com.pict2obj.ui.arphoto.ArMediaSection
import com.pict2obj.studio.nearest
import java.io.File

@Composable
fun ScanScreen(
    scanId: String,
    onBack: () -> Unit,
    onOpenArPhoto: () -> Unit = {},
    viewModel: ScanViewModel = viewModel(key = scanId) {
        ScanViewModel(this[androidx.lifecycle.ViewModelProvider.AndroidViewModelFactory.APPLICATION_KEY]!!, scanId)
    },
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle

    BackHandler(onBack = onBack)
    LaunchedEffect(Unit) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            viewModel.effects.collect { effect ->
                when (effect) {
                    is ScanEffect.ShareImages -> shareImages(context, effect.files)
                    is ScanEffect.ShareFile -> shareFile(context, effect.file, effect.mimeType)
                }
            }
        }
    }

    ScanContent(uiState = uiState, onBack = onBack, onOpenArPhoto = onOpenArPhoto, actions = viewModel)
}

@Composable
private fun ScanContent(uiState: ScanUiState, onBack: () -> Unit, onOpenArPhoto: () -> Unit, actions: ScanActions) {
    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 8.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onBack) { Text(stringResource(R.string.scan_back)) }
                Text(
                    uiState.scanId.removePrefix("scan_"),
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.padding(start = 8.dp),
                )
            }
            Spacer(Modifier.height(12.dp))
            when (val studio = uiState.studio) {
                StudioState.Loading -> Progress(stringResource(R.string.scan_loading), null)
                StudioState.NotProcessed -> NotProcessed(actions::process)
                is StudioState.DownloadingModel -> Progress(
                    if (studio.percent == null) {
                        stringResource(R.string.scan_downloading_model)
                    } else {
                        stringResource(R.string.scan_downloading_model_percent, studio.percent)
                    },
                    studio.percent?.let { it / 100f },
                )
                is StudioState.Processing -> Progress(
                    stringResource(R.string.scan_processing, studio.done, studio.total),
                    if (studio.total > 0) studio.done.toFloat() / studio.total else null,
                )
                is StudioState.Failed -> Failed(studio.error, actions::process, actions::processSimplified)
                is StudioState.Ready -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        TabChip(uiState.tab, ScanTab.Mesh, R.string.scan_tab_3d, actions)
                        TabChip(uiState.tab, ScanTab.Photos, R.string.scan_tab_photos, actions)
                    }
                    Spacer(Modifier.height(8.dp))
                    when (uiState.tab) {
                        ScanTab.Photos -> Spin(
                            studio.frames,
                            uiState.isSharing,
                            actions::shareOne,
                            { actions.shareSet(it, SHARE_SET_SIZE) },
                            actions::process,
                        )
                        ScanTab.Mesh -> MeshTab(uiState, actions)
                    }
                }
            }
            if (uiState.studio is StudioState.Ready) {
                Spacer(Modifier.height(20.dp))
                ArMediaSection(scanId = uiState.scanId, onOpenAr = onOpenArPhoto)
            }
        }
    }
}

@Composable
private fun NotProcessed(onProcess: () -> Unit) {
    Text(stringResource(R.string.scan_cutout_explain), style = MaterialTheme.typography.bodyLarge)
    Spacer(Modifier.height(20.dp))
    Button(onClick = onProcess, modifier = Modifier.fillMaxWidth().height(56.dp)) {
        Text(stringResource(R.string.scan_cutout_button), style = MaterialTheme.typography.titleMedium)
    }
}

@Composable
private fun Progress(label: String, fraction: Float?) {
    Text(label, style = MaterialTheme.typography.bodyLarge)
    Spacer(Modifier.height(12.dp))
    if (fraction == null) {
        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
    } else {
        LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
    }
}

@Composable
private fun Failed(error: StudioError, onRetry: () -> Unit, onSimplified: () -> Unit) {
    val message = when (error) {
        StudioError.ModelUnavailable -> R.string.scan_error_model
        StudioError.NothingFound -> R.string.scan_error_nothing
        StudioError.Unknown -> R.string.scan_error_unknown
    }
    Text(stringResource(message), color = MaterialTheme.colorScheme.error)
    Spacer(Modifier.height(16.dp))
    Button(onClick = onRetry) { Text(stringResource(R.string.scan_retry)) }
    if (error == StudioError.ModelUnavailable) {
        Spacer(Modifier.height(8.dp))
        OutlinedButton(onClick = onSimplified, modifier = Modifier.fillMaxWidth()) {
            Text(stringResource(R.string.scan_simplified))
        }
        Text(
            stringResource(R.string.scan_simplified_hint),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun Spin(
    frames: List<SpinFrame>,
    isSharing: Boolean,
    onShareOne: (SpinFrame) -> Unit,
    onShareSet: (SpinFrame) -> Unit,
    onRedo: () -> Unit,
) {
    val views = remember(frames) { frames.map { it.view } }
    val elevationRange = remember(views) {
        views.minOf { it.elevationDeg }..views.maxOf { it.elevationDeg }
    }
    var azimuth by remember(frames) { mutableFloatStateOf(views.first().azimuthDeg) }
    var elevation by remember(frames) {
        mutableFloatStateOf(views.map { it.elevationDeg }.sorted()[views.size / 2])
    }
    var zoom by remember(frames) { mutableFloatStateOf(1f) }
    val current = frames[views.nearest(azimuth, elevation)]

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(1f)
            .clip(RoundedCornerShape(16.dp))
            .background(Color.White)
            .pointerInput(frames) {
                // One finger turns the object, two fingers pinch to zoom.
                detectTransformGestures { _, pan, gestureZoom, _ ->
                    zoom = (zoom * gestureZoom).coerceIn(MIN_SPIN_ZOOM, MAX_SPIN_ZOOM)
                    azimuth -= pan.x * DEGREES_PER_PX / zoom
                    elevation = (elevation + pan.y * DEGREES_PER_PX / zoom)
                        .coerceIn(elevationRange.start, elevationRange.endInclusive)
                }
            },
    ) {
        Image(
            bitmap = current.bitmap,
            contentDescription = stringResource(R.string.scan_spin_description),
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    scaleX = zoom
                    scaleY = zoom
                },
        )
    }
    Spacer(Modifier.height(8.dp))
    Text(
        stringResource(R.string.scan_spin_hint, frames.size),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Spacer(Modifier.height(16.dp))
    Button(
        onClick = { onShareSet(current) },
        enabled = !isSharing,
        modifier = Modifier.fillMaxWidth().height(52.dp),
    ) { Text(stringResource(R.string.scan_share_set, SHARE_SET_SIZE)) }
    Spacer(Modifier.height(8.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
        OutlinedButton(onClick = { onShareOne(current) }, enabled = !isSharing, modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.scan_share_one))
        }
        OutlinedButton(onClick = onRedo, enabled = !isSharing, modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.scan_redo))
        }
    }
}

private fun shareFile(context: Context, file: File, mimeType: String) {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    val send = Intent(Intent.ACTION_SEND).apply {
        type = mimeType
        putExtra(Intent.EXTRA_STREAM, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(send, context.getString(R.string.scan_model_share_chooser)))
}

@Composable
private fun TabChip(current: ScanTab, tab: ScanTab, label: Int, actions: ScanActions) {
    FilterChip(
        selected = current == tab,
        onClick = { actions.selectTab(tab) },
        label = { Text(stringResource(label)) },
    )
}

@Composable
private fun MeshTab(uiState: ScanUiState, actions: ScanActions) {
    when (val mesh = uiState.mesh) {
        MeshState.None -> {
            Text(stringResource(R.string.scan_mesh_explain), style = MaterialTheme.typography.bodyLarge)
            Spacer(Modifier.height(20.dp))
            Button(onClick = actions::createMesh, modifier = Modifier.fillMaxWidth().height(56.dp)) {
                Text(stringResource(R.string.scan_mesh_button), style = MaterialTheme.typography.titleMedium)
            }
        }
        MeshState.Building -> Progress(stringResource(R.string.scan_mesh_building), null)
        is MeshState.Failed -> {
            Text(stringResource(R.string.scan_mesh_failed), color = MaterialTheme.colorScheme.error)
            if (mesh.detail.isNotBlank()) {
                Spacer(Modifier.height(8.dp))
                Text(
                    stringResource(R.string.scan_mesh_failed_detail, mesh.detail),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            Spacer(Modifier.height(16.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = actions::createMesh) { Text(stringResource(R.string.scan_retry)) }
                OutlinedButton(onClick = { actions.selectObject("") }) { Text(stringResource(R.string.object_back_to_saved)) }
            }
        }
        is MeshState.Ready -> MeshReady(mesh, uiState.isSharing, uiState.scanId, actions)
    }
}

@Composable
private fun MeshReady(mesh: MeshState.Ready, isSharing: Boolean, scanId: String, actions: ScanActions) {
    var capture by remember { mutableStateOf<(((android.graphics.Bitmap) -> Unit) -> Unit)?>(null) }
    var recordSpin by remember { mutableStateOf<((File, (Float) -> Unit, (File?) -> Unit) -> Unit)?>(null) }
    // null: not recording; else progress 0..1.
    var spinProgress by remember(mesh.glb) { mutableStateOf<Float?>(null) }
    var spinFailed by remember(mesh.glb) { mutableStateOf(false) }
    val context = LocalContext.current
    val scanDir = remember(scanId) { com.pict2obj.scans.ScanRepository(context).directory(scanId) }
    ObjectPicker(mesh, actions)
    Spacer(Modifier.height(8.dp))
    if (mesh.photos != null) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(
                selected = mesh.photoMode,
                onClick = { actions.setPhotoMode(true) },
                label = { Text(stringResource(R.string.object_mode_photo)) },
            )
            FilterChip(
                selected = !mesh.photoMode,
                onClick = { actions.setPhotoMode(false) },
                label = { Text(stringResource(R.string.object_mode_texture)) },
            )
        }
        Spacer(Modifier.height(8.dp))
    }
    MeshViewer(
        glb = mesh.glb,
        onCaptureReady = { capture = it },
        onSpinReady = { recordSpin = it },
        photos = mesh.photos,
        scanDir = scanDir,
        photoMode = mesh.photoMode,
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(1f)
            .clip(RoundedCornerShape(16.dp)),
    )
    Spacer(Modifier.height(8.dp))
    val hint = when {
        mesh.photoMode -> R.string.object_mode_photo_hint
        mesh.photosOutdated -> R.string.object_mode_photo_outdated
        else -> R.string.scan_model_hint
    }
    Text(
        stringResource(hint),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Spacer(Modifier.height(16.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
        Button(
            onClick = { capture?.invoke { bitmap -> actions.shareImage(bitmap) } },
            enabled = !isSharing && capture != null,
            modifier = Modifier.weight(1f),
        ) { Text(stringResource(R.string.scan_share_image)) }
        Button(onClick = actions::shareMeshFile, enabled = !isSharing, modifier = Modifier.weight(1f)) {
            Text(stringResource(R.string.scan_share_glb))
        }
    }
    Spacer(Modifier.height(8.dp))
    val progress = spinProgress
    Button(
        onClick = {
            val record = recordSpin ?: return@Button
            spinFailed = false
            spinProgress = 0f
            record(
                actions.spinVideoFile(),
                { spinProgress = it },
                { file ->
                    spinProgress = null
                    if (file != null) actions.shareVideo(file) else spinFailed = true
                },
            )
        },
        enabled = !isSharing && recordSpin != null && progress == null,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Text(
            if (progress == null) {
                stringResource(R.string.object_share_video)
            } else {
                stringResource(R.string.object_video_progress, (progress * 100).toInt())
            },
        )
    }
    if (spinFailed) {
        Text(stringResource(R.string.object_video_failed), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
    }
    Spacer(Modifier.height(8.dp))
    OutlinedButton(onClick = actions::createMesh, enabled = !isSharing && progress == null, modifier = Modifier.fillMaxWidth()) {
        Text(stringResource(R.string.object_new))
    }
}

/** Saved objects of the scan: pick one to show, share or delete. */
@Composable
private fun ObjectPicker(mesh: MeshState.Ready, actions: ScanActions) {
    var expanded by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }
    val selected = mesh.objects.firstOrNull { it.id == mesh.selectedId } ?: return
    val index = mesh.objects.indexOf(selected)
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        Box(modifier = Modifier.weight(1f)) {
            OutlinedButton(onClick = { expanded = true }, modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        stringResource(R.string.object_title, mesh.objects.size - index, objectDate(selected.createdMs)),
                        style = MaterialTheme.typography.titleSmall,
                    )
                    Text(
                        objectSettings(selected),
                        style = MaterialTheme.typography.bodySmall,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                if (mesh.objects.size > 1) Text(" ▾")
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                mesh.objects.forEachIndexed { i, obj ->
                    DropdownMenuItem(
                        text = {
                            Column {
                                Text(stringResource(R.string.object_title, mesh.objects.size - i, objectDate(obj.createdMs)))
                                Text(objectSettings(obj), style = MaterialTheme.typography.bodySmall)
                            }
                        },
                        onClick = {
                            expanded = false
                            if (obj.id != mesh.selectedId) actions.selectObject(obj.id)
                        },
                    )
                }
            }
        }
        TextButton(onClick = { confirmDelete = true }) { Text(stringResource(R.string.object_delete)) }
    }
    if (confirmDelete) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text(stringResource(R.string.object_delete_title)) },
            text = { Text(stringResource(R.string.object_delete_text)) },
            confirmButton = {
                TextButton(onClick = {
                    confirmDelete = false
                    actions.deleteObject(selected.id)
                }) { Text(stringResource(R.string.object_delete)) }
            },
            dismissButton = {
                TextButton(onClick = { confirmDelete = false }) { Text(stringResource(R.string.object_cancel)) }
            },
        )
    }
}

@Composable
private fun objectSettings(obj: MeshObjectUi): String =
    if (obj.imported || obj.settings.isEmpty()) stringResource(R.string.object_imported) else obj.settings

private fun objectDate(ms: Long): String =
    java.text.SimpleDateFormat("d MMM HH:mm", java.util.Locale.FRANCE).format(java.util.Date(ms))

private fun shareImages(context: Context, files: List<File>) {
    val uris = ArrayList<Uri>(files.map { FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", it) })
    val send = if (uris.size == 1) {
        Intent(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, uris.first())
    } else {
        Intent(Intent.ACTION_SEND_MULTIPLE).putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
    }.apply {
        type = "image/jpeg"
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(send, context.getString(R.string.scan_share_chooser)))
}

private const val DEGREES_PER_PX = 0.35f
private const val MIN_SPIN_ZOOM = 0.5f
private const val MAX_SPIN_ZOOM = 4f
private const val SHARE_SET_SIZE = 8
