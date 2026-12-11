package com.pict2obj.mesh

import org.json.JSONObject
import java.io.File

/**
 * The 3D objects saved for one scan. Every "Create the 3D object" run adds one, in
 * mesh/objects/<id>/ (objet.glb, info.json, photos.json for the viewer's photo mode), so earlier
 * results are kept. The selected object is also copied to mesh/objet.glb, the file the AR mode,
 * the scan zip and the PC app use.
 */
class MeshLibrary(private val scanDir: File) {

    /** One saved object. [settings] is a short description of how it was made. */
    data class Entry(
        val id: String,
        val directory: File,
        val createdMs: Long,
        val settings: String,
        val imported: Boolean,
        val studioStamp: String?,
    ) {
        val glb: File get() = File(directory, GLB)
        val photos: File get() = File(directory, PHOTOS)
    }

    private val meshDir = File(scanDir, "mesh")
    private val objectsDir = File(meshDir, "objects")
    private val selectedFile = File(meshDir, SELECTED)

    /** The file other parts of the app read: a copy of the selected object. */
    val current: File get() = File(meshDir, GLB)

    /** Saved objects, newest first. */
    fun list(): List<Entry> =
        objectsDir.listFiles { f -> f.isDirectory && File(f, GLB).isFile }
            .orEmpty()
            .map(::readEntry)
            .sortedByDescending { it.createdMs }

    /** Folder for a new object (not listed until its GLB exists). */
    fun newDirectory(): File {
        var t = System.currentTimeMillis()
        var dir: File
        do {
            dir = File(objectsDir, "obj_${t++}")
        } while (dir.exists())
        check(dir.mkdirs()) { "Cannot create $dir" }
        return dir
    }

    /** Records how the object in [dir] was made. */
    fun writeInfo(dir: File, settings: String, imported: Boolean, studioStamp: String?) {
        val json = JSONObject()
            .put("created_ms", System.currentTimeMillis())
            .put("settings", settings)
            .put("imported", imported)
        if (studioStamp != null) json.put("studio_stamp", studioStamp)
        writeAtomically(File(dir, INFO), json.toString(2))
    }

    fun selectedId(): String? =
        runCatching { JSONObject(selectedFile.readText()).optString("id").ifEmpty { null } }.getOrNull()

    /** Makes [entry] the current object (copied to mesh/objet.glb). */
    fun select(entry: Entry) {
        meshDir.mkdirs()
        val tmp = File(meshDir, "$GLB.tmp")
        entry.glb.copyTo(tmp, overwrite = true)
        if (current.exists()) current.delete()
        check(tmp.renameTo(current)) { "Cannot replace $current" }
        writeAtomically(
            selectedFile,
            JSONObject()
                .put("id", entry.id)
                .put("length", current.length())
                .put("modified", current.lastModified())
                .toString(),
        )
    }

    /** Deletes [entry]; if it was the current one, the newest remaining object becomes current. */
    fun delete(entry: Entry): Entry? {
        val wasSelected = selectedId() == entry.id
        entry.directory.deleteRecursively()
        if (!wasSelected) return list().firstOrNull { it.id == selectedId() }
        val next = list().firstOrNull()
        if (next != null) {
            select(next)
        } else {
            current.delete()
            selectedFile.delete()
        }
        return next
    }

    /**
     * Brings a mesh/objet.glb that is not one of the saved objects into the list: one made by an
     * earlier version of the app, or brought by an imported zip (PC app). Returns the current
     * object, if any.
     */
    fun syncCurrent(): Entry? {
        val entries = list()
        if (!current.isFile) {
            val chosen = entries.firstOrNull { it.id == selectedId() } ?: entries.firstOrNull()
            chosen?.let(::select)
            return chosen
        }
        val marker = runCatching { JSONObject(selectedFile.readText()) }.getOrNull()
        val selected = entries.firstOrNull { it.id == marker?.optString("id") }
        val unchanged = selected != null &&
            marker!!.optLong("length") == current.length() &&
            marker.optLong("modified") == current.lastModified()
        if (unchanged) return selected
        // Same content as a saved object (for example the phone's own zip imported back)?
        entries.firstOrNull { sameContent(it.glb, current) }?.let {
            select(it)
            return it
        }
        val dir = newDirectory()
        current.copyTo(File(dir, GLB), overwrite = true)
        writeInfo(dir, settings = "", imported = true, studioStamp = null)
        val entry = readEntry(dir)
        select(entry)
        return entry
    }

    private fun readEntry(dir: File): Entry {
        val info = runCatching { JSONObject(File(dir, INFO).readText()) }.getOrNull()
        return Entry(
            id = dir.name,
            directory = dir,
            createdMs = info?.optLong("created_ms")?.takeIf { it > 0 } ?: File(dir, GLB).lastModified(),
            settings = info?.optString("settings").orEmpty(),
            imported = info?.optBoolean("imported") == true,
            studioStamp = info?.optString("studio_stamp")?.ifEmpty { null },
        )
    }

    private fun sameContent(a: File, b: File): Boolean {
        if (a.length() != b.length()) return false
        a.inputStream().buffered().use { x ->
            b.inputStream().buffered().use { y ->
                while (true) {
                    val c = x.read()
                    if (c != y.read()) return false
                    if (c < 0) return true
                }
            }
        }
    }

    private fun writeAtomically(file: File, text: String) {
        file.parentFile?.mkdirs()
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(text)
        if (file.exists()) file.delete()
        check(tmp.renameTo(file)) { "Cannot write $file" }
    }

    companion object {
        const val GLB = "objet.glb"
        const val INFO = "info.json"
        const val PHOTOS = "photos.json"
        private const val SELECTED = "selected.json"

        /** Identifies the cut-out views a photo mode was made with (redoing the cut-out changes them). */
        fun studioStamp(viewsJson: File): String? =
            if (viewsJson.isFile) "${viewsJson.length()}-${viewsJson.lastModified()}" else null
    }
}
