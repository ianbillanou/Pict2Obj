package com.pict2obj.ar

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** A photo or video taken in AR mode, stored in the object's folder (scan/ar/). */
data class ArMediaItem(val file: File) {
    val isVideo: Boolean get() = file.extension == "mp4"
    val mimeType: String get() = if (isVideo) "video/mp4" else "image/jpeg"
}

object ArMedia {
    private const val FOLDER = "ar"
    private const val GALLERY_ALBUM = "Pict2Obj"

    fun directory(scanDir: File) = File(scanDir, FOLDER)

    /** The object's own 3D model, written by the mesh step, or null if it was not created yet. */
    fun objectGlb(scanDir: File): File? = File(scanDir, "mesh/objet.glb").takeIf { it.isFile }

    fun newPhotoFile(scanDir: File) = newFile(scanDir, "photo", "jpg")

    fun newVideoFile(scanDir: File) = newFile(scanDir, "video", "mp4")

    private fun newFile(scanDir: File, kind: String, extension: String): File {
        val dir = directory(scanDir).apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        var file = File(dir, "${kind}_$stamp.$extension")
        var n = 2
        while (file.exists()) file = File(dir, "${kind}_${stamp}_${n++}.$extension")
        return file
    }

    suspend fun list(scanDir: File): List<ArMediaItem> = withContext(Dispatchers.IO) {
        directory(scanDir).listFiles { f -> f.isFile && f.length() > 0 && (f.extension == "jpg" || f.extension == "mp4") }
            .orEmpty()
            .sortedByDescending { it.lastModified() }
            .map(::ArMediaItem)
    }

    suspend fun thumbnail(item: ArMediaItem, maxSize: Int): Bitmap? = withContext(Dispatchers.IO) {
        if (item.isVideo) {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(item.file.path)
                retriever.getFrameAtTime(0)?.let { scaled(it, maxSize) }
            } catch (e: Exception) {
                null
            } finally {
                retriever.release()
            }
        } else {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(item.file.path, bounds)
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxSize) sample *= 2
            BitmapFactory.decodeFile(item.file.path, BitmapFactory.Options().apply { inSampleSize = sample })
        }
    }

    private fun scaled(bitmap: Bitmap, maxSize: Int): Bitmap {
        val ratio = maxSize.toFloat() / maxOf(bitmap.width, bitmap.height)
        if (ratio >= 1f) return bitmap
        return Bitmap.createScaledBitmap(bitmap, (bitmap.width * ratio).toInt(), (bitmap.height * ratio).toInt(), true)
            .also { if (it !== bitmap) bitmap.recycle() }
    }

    suspend fun delete(item: ArMediaItem) = withContext(Dispatchers.IO) { item.file.delete() }

    /** Copies the file into the phone's gallery (Pictures/Pict2Obj or Movies/Pict2Obj). */
    @Suppress("DEPRECATION")
    suspend fun saveToGallery(context: Context, item: ArMediaItem): Boolean = withContext(Dispatchers.IO) {
        try {
            val resolver = context.contentResolver
            if (Build.VERSION.SDK_INT >= 29) {
                val collection = if (item.isVideo) {
                    MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
                } else {
                    MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
                }
                val root = if (item.isVideo) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES
                val values = ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, item.file.name)
                    put(MediaStore.MediaColumns.MIME_TYPE, item.mimeType)
                    put(MediaStore.MediaColumns.RELATIVE_PATH, "$root/$GALLERY_ALBUM")
                    put(MediaStore.MediaColumns.IS_PENDING, 1)
                }
                val uri = resolver.insert(collection, values) ?: return@withContext false
                resolver.openOutputStream(uri)?.use { out -> item.file.inputStream().use { it.copyTo(out) } }
                    ?: return@withContext false
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                true
            } else {
                val root = Environment.getExternalStoragePublicDirectory(
                    if (item.isVideo) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES,
                )
                val target = File(root, "$GALLERY_ALBUM/${item.file.name}")
                target.parentFile?.mkdirs()
                item.file.copyTo(target, overwrite = true)
                android.media.MediaScannerConnection.scanFile(context, arrayOf(target.path), arrayOf(item.mimeType), null)
                true
            }
        } catch (e: Exception) {
            android.util.Log.w("ArMedia", "Saving to gallery failed", e)
            false
        }
    }
}
