package com.pict2obj.ui.home

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.pict2obj.R
import com.pict2obj.capture.CaptureSettings
import com.pict2obj.scans.ScanImporter
import com.pict2obj.scans.ScanSummary
import java.io.File

@Composable
fun HomeScreen(onNewScan: () -> Unit, onOpenScan: (String) -> Unit, onOpenSettings: () -> Unit, viewModel: HomeViewModel = viewModel()) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle

    LifecycleResumeEffect(Unit) {
        viewModel.refresh()
        onPauseOrDispose { }
    }
    LaunchedEffect(Unit) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            viewModel.effects.collect { effect ->
                when (effect) {
                    is HomeEffect.ShareZip -> shareZip(context, effect.file)
                    is HomeEffect.OpenSheet -> openPdf(context, effect.file)
                    is HomeEffect.Imported -> Toast.makeText(context, importMessage(context, effect.result), Toast.LENGTH_LONG).show()
                    is HomeEffect.ImportFailed -> Toast.makeText(
                        context,
                        if (effect.notAScan) R.string.home_import_failed else R.string.home_import_error,
                        Toast.LENGTH_LONG,
                    ).show()
                }
            }
        }
    }

    // A file shared to Pict2Obj from another app (WhatsApp "Partager", "Ouvrir avec").
    val incoming by IncomingImport.pending.collectAsStateWithLifecycle()
    LaunchedEffect(incoming, uiState.importing) {
        if (incoming != null && !uiState.importing) IncomingImport.take()?.let(viewModel::importScan)
    }

    // Any file type: zips come with several MIME types depending on the app that saved them.
    val importLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        uri?.let(viewModel::importScan)
    }

    // Read on each visit: Settings replaces this screen, so a new choice shows on return.
    val sheetFormat = remember { CaptureSettings.sheetFormat(context).name }

    HomeContent(
        uiState = uiState,
        sheetFormat = sheetFormat,
        onImport = { importLauncher.launch(arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream", "*/*")) },
        onNewScan = onNewScan,
        onOpenSheet = viewModel::openMarkerSheet,
        onOpenSettings = onOpenSettings,
        onOpen = onOpenScan,
        onShare = viewModel::share,
        onDelete = viewModel::delete,
        loadThumbnail = viewModel::thumbnail,
    )
}

@Composable
private fun HomeContent(
    uiState: HomeUiState,
    sheetFormat: String,
    onNewScan: () -> Unit,
    onOpenSheet: () -> Unit,
    onOpenSettings: () -> Unit,
    onImport: () -> Unit,
    onOpen: (String) -> Unit,
    onShare: (ScanSummary) -> Unit,
    onDelete: (ScanSummary) -> Unit,
    loadThumbnail: suspend (ScanSummary) -> Bitmap?,
) {
    var pendingDelete by remember { mutableStateOf<ScanSummary?>(null) }

    Surface(modifier = Modifier.fillMaxSize()) {
        Column(
            modifier = Modifier
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .padding(horizontal = 20.dp, vertical = 16.dp),
        ) {
            Text(stringResource(R.string.app_name), style = MaterialTheme.typography.headlineLarge)
            Text(
                stringResource(R.string.home_subtitle),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(20.dp))
            Button(onClick = onNewScan, modifier = Modifier.fillMaxWidth().height(56.dp)) {
                Text(stringResource(R.string.home_new_scan), style = MaterialTheme.typography.titleMedium)
            }
            TextButton(onClick = onOpenSheet, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.home_marker_sheet, sheetFormat))
            }
            TextButton(onClick = onImport, enabled = !uiState.importing, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(if (uiState.importing) R.string.home_importing else R.string.home_import))
            }
            TextButton(onClick = onOpenSettings, modifier = Modifier.fillMaxWidth()) {
                Text(stringResource(R.string.settings_open))
            }
            Spacer(Modifier.height(20.dp))
            if (uiState.scans.isEmpty()) {
                Text(stringResource(R.string.home_empty), color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            LazyColumn(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                items(uiState.scans, key = { it.id }) { scan ->
                    ScanCard(
                        scan = scan,
                        isSharing = uiState.sharingScanId == scan.id,
                        onOpen = { onOpen(scan.id) },
                        onShare = { onShare(scan) },
                        onDelete = { pendingDelete = scan },
                        loadThumbnail = loadThumbnail,
                    )
                }
            }
        }
    }

    pendingDelete?.let { scan ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text(stringResource(R.string.home_delete_title)) },
            text = { Text(stringResource(R.string.home_delete_text)) },
            confirmButton = {
                TextButton(onClick = {
                    onDelete(scan)
                    pendingDelete = null
                }) { Text(stringResource(R.string.home_delete)) }
            },
            dismissButton = {
                TextButton(onClick = { pendingDelete = null }) { Text(stringResource(R.string.home_cancel)) }
            },
        )
    }
}

@Composable
private fun ScanCard(
    scan: ScanSummary,
    isSharing: Boolean,
    onOpen: () -> Unit,
    onShare: () -> Unit,
    onDelete: () -> Unit,
    loadThumbnail: suspend (ScanSummary) -> Bitmap?,
) {
    val thumbnail by produceState<Bitmap?>(null, scan.id) { value = loadThumbnail(scan) }
    Card(onClick = onOpen, modifier = Modifier.fillMaxWidth()) {
        Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier
                    .size(72.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant),
            ) {
                thumbnail?.let {
                    Image(
                        bitmap = it.asImageBitmap(),
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                }
            }
            Column(modifier = Modifier.padding(start = 12.dp).weight(1f)) {
                Text(scan.id.removePrefix("scan_"), style = MaterialTheme.typography.titleSmall)
                Text(stringResource(R.string.home_photos, scan.photoCount), style = MaterialTheme.typography.bodySmall)
                if (scan.fromPc) {
                    Text(
                        stringResource(R.string.home_from_pc),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
                Row {
                    TextButton(onClick = onOpen) { Text(stringResource(R.string.home_open)) }
                    TextButton(onClick = onShare, enabled = !isSharing) {
                        Text(stringResource(if (isSharing) R.string.home_preparing else R.string.home_share))
                    }
                    TextButton(onClick = onDelete) { Text(stringResource(R.string.home_delete)) }
                }
            }
        }
    }
}

private fun importMessage(context: Context, result: ScanImporter.Result): String {
    val name = result.scanId.removePrefix("scan_")
    val base = context.getString(if (result.updated) R.string.home_import_updated else R.string.home_import_added, name)
    return if (result.hasObject || result.hasSplat) base else base + " " + context.getString(R.string.home_import_no_3d)
}

private fun shareZip(context: Context, file: File) {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    val send = Intent(Intent.ACTION_SEND).apply {
        type = "application/zip"
        putExtra(Intent.EXTRA_STREAM, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(send, context.getString(R.string.home_share_chooser)))
}

private fun openPdf(context: Context, file: File) {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    val view = Intent(Intent.ACTION_VIEW).apply {
        setDataAndType(uri, "application/pdf")
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(view, context.getString(R.string.home_marker_sheet_title)))
}
