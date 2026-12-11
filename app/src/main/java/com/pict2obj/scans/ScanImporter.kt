package com.pict2obj.scans

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.zip.ZipInputStream

/**
 * Imports a scan zip into the scans folder: one shared from this phone, or the same zip completed
 * by the Pict2Obj PC app (mesh/objet.glb, model/model.ply + info.json, pc/reconstruction.json,
 * see docs/scan_format.md). A scan that already exists (same folder name) is updated in place:
 * model/ is replaced if the zip brings one, every other file is overwritten. The phone's saved 3D
 * objects (mesh/objects/) are kept: a mesh/objet.glb from the zip is added to them when the scan
 * is next opened (see MeshLibrary.syncCurrent).
 * Pure JVM code so it can be tested off the device.
 */
class ScanImporter(private val root: File) {

    data class Result(
        val scanId: String,
        val updated: Boolean,
        val hasObject: Boolean,
        val hasSplat: Boolean,
        val fromPc: Boolean,
    )

    class InvalidScanException(message: String) : IOException(message)

    fun import(input: InputStream, displayName: String?): Result {
        root.mkdirs()
        val staging = File(root, ".import_${System.nanoTime()}")
        try {
            check(staging.mkdirs()) { "Cannot create $staging" }
            extract(input, staging)
            val transforms = staging.walkTopDown()
                .filter { it.isFile && it.name == TRANSFORMS && !it.path.contains("__MACOSX") }
                .minByOrNull { it.relativeTo(staging).path.count { c -> c == File.separatorChar } }
                ?: throw InvalidScanException("No $TRANSFORMS in the zip")
            val scanRoot = transforms.parentFile!!
            val photos = File(scanRoot, "images").listFiles { f -> f.extension.equals("jpg", ignoreCase = true) }?.size ?: 0
            if (photos == 0) throw InvalidScanException("No photos in the zip")

            val scanId = chooseId(scanRoot.takeIf { it != staging }?.name, displayName)
            val target = File(root, scanId)
            val updated = target.isDirectory
            if (updated) {
                REPLACED_DIRS.filter { File(scanRoot, it).exists() }.forEach { File(target, it).deleteRecursively() }
            }
            moveTree(scanRoot, target)
            return Result(
                scanId = scanId,
                updated = updated,
                hasObject = File(target, "mesh/objet.glb").isFile,
                hasSplat = File(target, "model/info.json").isFile &&
                    (File(target, "model/model.ply").isFile || File(target, "model/model.pgs").isFile),
                fromPc = File(target, PC_MARKER).isFile,
            )
        } finally {
            staging.deleteRecursively()
        }
    }

    private fun extract(input: InputStream, staging: File) {
        val base = staging.canonicalPath + File.separator
        var entries = 0
        ZipInputStream(input.buffered()).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                // Zips made on Windows may use backslashes.
                val name = entry.name.replace('\\', '/').trimStart('/')
                if (name.isEmpty()) continue
                val out = File(staging, name)
                // Refuse entries that would land outside the staging folder ("../").
                if (!out.canonicalPath.startsWith(base)) throw InvalidScanException("Unsafe path in zip: ${entry.name}")
                if (entry.isDirectory) {
                    out.mkdirs()
                } else {
                    out.parentFile?.mkdirs()
                    out.outputStream().use { zip.copyTo(it) }
                    entries++
                }
            }
        }
        if (entries == 0) throw InvalidScanException("Empty or unreadable zip")
    }

    /** Moves every file of [from] into [to], replacing files that already exist. */
    private fun moveTree(from: File, to: File) {
        from.walkTopDown().filter { it.isFile }.forEach { file ->
            val dest = File(to, file.relativeTo(from).path)
            dest.parentFile?.mkdirs()
            if (dest.exists()) dest.delete()
            if (!file.renameTo(dest)) {
                file.copyTo(dest, overwrite = true)
            }
        }
    }

    private fun chooseId(folderName: String?, displayName: String?): String {
        val fromFolder = folderName?.let(::sanitize)
        if (!fromFolder.isNullOrEmpty()) return fromFolder
        val fromFile = displayName
            ?.substringAfterLast('/')
            // WhatsApp and some browsers save a zip as .bin or with no extension.
            ?.let { n -> n.substringBeforeLast('.').takeIf { n.substringAfterLast('.', "").lowercase() in setOf("zip", "bin") } ?: n }
            ?.removeSuffix("_PC")
            ?.let(::sanitize)
        if (!fromFile.isNullOrEmpty()) return fromFile
        return "import_${System.currentTimeMillis()}"
    }

    private fun sanitize(name: String): String =
        name.replace(Regex("[^A-Za-z0-9_-]"), "_").trimStart('_', '-').take(80)

    companion object {
        const val TRANSFORMS = "transforms.json"
        const val PC_MARKER = "pc/reconstruction.json"
        /** Folders that hold a reconstruction: replaced as a whole when the zip brings them. */
        val REPLACED_DIRS = listOf("model")
    }
}
