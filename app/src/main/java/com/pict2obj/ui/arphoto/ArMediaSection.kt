package com.pict2obj.ui.arphoto

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.widget.Toast
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.LifecycleResumeEffect
import com.pict2obj.R
import com.pict2obj.ar.ArMedia
import com.pict2obj.ar.ArMediaItem
import com.pict2obj.scans.ScanRepository
import kotlinx.coroutines.launch

/** In an object's page: button to open AR mode, and the photos/videos taken with it. */
@Composable
fun ArMediaSection(scanId: String, onOpenAr: () -> Unit, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val scanDir = remember(scanId) { ScanRepository(context).directory(scanId) }
    var refresh by remember { mutableIntStateOf(0) }
    LifecycleResumeEffect(Unit) {
        refresh++
        onPauseOrDispose { }
    }
    val mediaItems by produceState(emptyList<ArMediaItem>(), scanDir, refresh) {
        value = ArMedia.list(scanDir)
    }
    var selected by remember { mutableStateOf<ArMediaItem?>(null) }
    val scope = rememberCoroutineScope()

    Column(modifier) {
        Button(onClick = onOpenAr, modifier = Modifier.fillMaxWidth().height(52.dp)) {
            Text(stringResource(R.string.ar_open))
        }
        if (mediaItems.isEmpty()) {
            Spacer(Modifier.height(4.dp))
            Text(
                stringResource(R.string.ar_media_empty),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            Spacer(Modifier.height(8.dp))
            Text(stringResource(R.string.ar_media_title), style = MaterialTheme.typography.titleSmall)
            Spacer(Modifier.height(4.dp))
            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                items(mediaItems, key = { it.file.path }) { item ->
                    Thumbnail(item, onClick = { selected = item })
                }
            }
        }
    }

    selected?.let { item ->
        AlertDialog(
            onDismissRequest = { selected = null },
            title = { Text(item.file.nameWithoutExtension) },
            text = {
                Column {
                    listOf(
                        R.string.ar_item_open to { openItem(context, item) },
                        R.string.ar_item_share to { shareItem(context, item) },
                        R.string.ar_item_gallery to {
                            scope.launch {
                                val ok = ArMedia.saveToGallery(context, item)
                                Toast.makeText(
                                    context,
                                    if (ok) R.string.ar_gallery_done else R.string.ar_gallery_failed,
                                    Toast.LENGTH_SHORT,
                                ).show()
                            }
                            Unit
                        },
                        R.string.ar_item_delete to {
                            scope.launch {
                                ArMedia.delete(item)
                                refresh++
                            }
                            Unit
                        },
                    ).forEach { (label, action) ->
                        TextButton(
                            onClick = {
                                selected = null
                                action()
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text(stringResource(label)) }
                    }
                }
            },
            confirmButton = {},
            dismissButton = { TextButton(onClick = { selected = null }) { Text(stringResource(R.string.ar_item_cancel)) } },
        )
    }
}

@Composable
private fun Thumbnail(item: ArMediaItem, onClick: () -> Unit) {
    val bitmap by produceState<Bitmap?>(null, item.file.path, item.file.lastModified()) {
        value = ArMedia.thumbnail(item, THUMB_PX)
    }
    Box(
        modifier = Modifier
            .size(width = 84.dp, height = 140.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(Color.DarkGray)
            .clickable(onClick = onClick),
    ) {
        bitmap?.let {
            Image(
                bitmap = it.asImageBitmap(),
                contentDescription = item.file.name,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize(),
            )
        }
        if (item.isVideo) {
            Surface(
                color = Color.Black.copy(alpha = 0.6f),
                shape = RoundedCornerShape(6.dp),
                modifier = Modifier.align(Alignment.Center),
            ) {
                Text(
                    "▶ " + stringResource(R.string.ar_item_video),
                    color = Color.White,
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                )
            }
        }
    }
}

private fun uriFor(context: Context, item: ArMediaItem) =
    FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", item.file)

private fun openItem(context: Context, item: ArMediaItem) {
    val intent = Intent(Intent.ACTION_VIEW)
        .setDataAndType(uriFor(context, item), item.mimeType)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    try {
        context.startActivity(intent)
    } catch (e: ActivityNotFoundException) {
        shareItem(context, item)
    }
}

private fun shareItem(context: Context, item: ArMediaItem) {
    val send = Intent(Intent.ACTION_SEND).apply {
        type = item.mimeType
        putExtra(Intent.EXTRA_STREAM, uriFor(context, item))
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(send, context.getString(R.string.ar_share_chooser)))
}

private const val THUMB_PX = 360
