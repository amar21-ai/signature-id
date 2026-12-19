package com.dsai.sigver.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import com.dsai.sigver.ml.EnrollAugment
import com.dsai.sigver.ml.Embedder
import com.dsai.sigver.ml.GrayImage
import com.dsai.sigver.ml.ModelConfig
import com.dsai.sigver.ml.Preprocessor
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.max
import kotlin.math.min
import kotlin.random.Random

/** One processed photo: what the model saw, its embedding and the time it took. */
class Capture(val proc: Preprocessor.Result, val emb: FloatArray, val ms: Long, val raw: Bitmap) {
    val preview: Bitmap by lazy { proc.input.toBitmap() }
}

data class Match(val client: Client, val score: Float, val confidence: Float, val accepted: Boolean)

/** Everything the UI needs: capture, enroll, identify, verify, storage. */
class SignatureEngine(private val ctx: Context) {
    val config = ModelConfig.load(ctx)
    private val embedder = Embedder(ctx, config)
    private val db = SignatureDb(ctx)
    private val prefs = ctx.getSharedPreferences("settings", Context.MODE_PRIVATE)

    @Volatile var clients: List<Client> = emptyList(); private set
    @Volatile private var gallery: Map<Long, List<FloatArray>> = emptyMap()
    private val timings = ArrayDeque<Long>()

    var strict: Boolean
        get() = prefs.getBoolean("strict", false)
        set(v) = prefs.edit().putBoolean("strict", v).apply()
    /** Test mode: enrollment samples and labelled verify checks are saved to build a real test set. */
    var testMode: Boolean
        get() = prefs.getBoolean("test_mode", false)
        set(v) = prefs.edit().putBoolean("test_mode", v).apply()

    val threshold: Float get() = if (strict) config.thresholdStrict else config.threshold
    val avgInferenceMs: Long get() = synchronized(timings) { if (timings.isEmpty()) 0 else timings.sum() / timings.size }

    init {
        migrateIfNeeded()
        reload()
    }

    private fun reload() {
        clients = db.clients()
        gallery = db.refs().groupBy({ it.clientId }, { it.emb })
    }

    // ------------------------------------------------------------------ capture

    fun loadBitmap(uri: Uri): Bitmap {
        if (Build.VERSION.SDK_INT >= 28) {
            val src = ImageDecoder.createSource(ctx.contentResolver, uri)
            return ImageDecoder.decodeBitmap(src) { d, info, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val s = max(info.size.width, info.size.height)
                if (s > 2048) { val f = 2048.0 / s; d.setTargetSize((info.size.width * f).toInt(), (info.size.height * f).toInt()) }
            }
        }
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        ctx.contentResolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, opts) }
        var sample = 1
        while (max(opts.outWidth, opts.outHeight) / (sample * 2) >= 2048) sample *= 2
        return ctx.contentResolver.openInputStream(uri).use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = sample })!!
        }
    }

    /** Photo -> preprocessing -> embedding. Throws NoInkException if no signature is found. */
    fun capture(bmp: Bitmap): Capture {
        val t0 = System.nanoTime()
        val proc = Preprocessor.process(bmp)
        val t1 = System.nanoTime()
        val emb = embedder.embed(proc.input)
        val ms = (System.nanoTime() - t0) / 1_000_000
        synchronized(timings) {
            timings.addLast((System.nanoTime() - t1) / 1_000_000)
            if (timings.size > 50) timings.removeFirst()
        }
        return Capture(proc, emb, ms, bmp)
    }

    // ------------------------------------------------------------------ enroll

    /** Lowest similarity between any two of the enrollment captures. */
    fun consistency(caps: List<Capture>): Float {
        var m = 1f
        for (i in caps.indices) for (j in i + 1 until caps.size) m = min(m, Embedder.dot(caps[i].emb, caps[j].emb))
        return m
    }

    fun isConsistent(caps: List<Capture>) = consistency(caps) >= config.enrollMinRefSim

    private fun refsFor(inks: List<GrayImage>, origEmbs: List<FloatArray>?): List<Triple<Boolean, FloatArray, ByteArray?>> {
        val out = ArrayList<Triple<Boolean, FloatArray, ByteArray?>>()
        val rnd = Random(1234)
        inks.forEachIndexed { i, ink ->
            val e = origEmbs?.get(i) ?: embedder.embed(Preprocessor.fitCanvas(ink))
            out += Triple(false, e, toPng(ink))
            for (v in EnrollAugment.views(ink, config.enrollAugViews, rnd)) out += Triple(true, embedder.embed(v), null)
        }
        return out
    }

    fun enroll(name: String, extId: String, caps: List<Capture>): Long {
        val id = db.addClient(name.trim(), extId.trim(), refsFor(caps.map { it.proc.inkCrop }, caps.map { it.emb }), config.version)
        reload()
        if (testMode) clients.firstOrNull { it.id == id }?.let { c -> caps.forEach { saveTestSample(c, "enroll", it) } }
        return id
    }

    /** Re-embed everyone from the stored ink crops when a new model version is shipped. */
    private fun migrateIfNeeded() {
        val rows = db.refs(withInk = true)
        if (rows.all { it.modelVersion == config.version }) return
        rows.filter { !it.augmented && it.inkPng != null }.groupBy { it.clientId }.forEach { (cid, rs) ->
            db.replaceRefs(cid, refsFor(rs.map { fromPng(it.inkPng!!) }, null), config.version)
        }
    }

    // ------------------------------------------------------------------ identify / verify

    /** "max": similarity to the closest reference. "proto": similarity to the normalised mean of the references. */
    private fun scoreClient(emb: FloatArray, refs: List<FloatArray>): Float {
        if (config.score != "proto") return refs.maxOf { Embedder.dot(emb, it) }
        val p = FloatArray(emb.size)
        for (r in refs) for (i in p.indices) p[i] += r[i]
        val n = kotlin.math.sqrt(p.fold(0f) { acc, v -> acc + v * v }).coerceAtLeast(1e-12f)
        return Embedder.dot(emb, p) / n
    }

    private fun match(c: Client, s: Float) = Match(c, s, config.confidence(s), s >= threshold)

    /** All clients ranked by score. The first one is the answer if accepted, otherwise "unknown". */
    fun identify(emb: FloatArray): List<Match> {
        val g = gallery
        return clients.mapNotNull { c -> g[c.id]?.let { match(c, scoreClient(emb, it)) } }.sortedByDescending { it.score }
    }

    fun verify(clientId: Long, emb: FloatArray): Match {
        val c = clients.first { it.id == clientId }
        return match(c, scoreClient(emb, gallery[clientId].orEmpty()))
    }

    fun delete(clientId: Long) {
        db.deleteClient(clientId)
        reload()
    }

    fun referenceImages(clientId: Long): List<Bitmap> =
        db.refs(withInk = true).filter { it.clientId == clientId && it.inkPng != null }.map { fromPng(it.inkPng!!).toBitmap() }

    fun refCount(clientId: Long) = gallery[clientId]?.size ?: 0

    // ------------------------------------------------------------------ activity + explanation

    fun logEvent(kind: String, m: Match?) {
        if (m == null) return
        db.addEvent(kind, if (m.accepted || kind == "verify") m.client.id else null,
            if (m.accepted || kind == "verify") m.client.name else "Unknown signer", m.accepted, m.score)
    }

    fun events(limit: Int = 50): List<Event> = db.events(limit)

    fun clearEvents() = db.clearEvents()

    /** The stored reference image of this client that is most similar to emb (shown next to the result). */
    fun closestReference(clientId: Long, emb: FloatArray): Bitmap? =
        db.refs(withInk = true).filter { it.clientId == clientId && it.inkPng != null }
            .maxByOrNull { Embedder.dot(emb, it.emb) }?.let { fromPng(it.inkPng!!).toBitmap() }

    // ------------------------------------------------------------------ tools

    private fun toPng(g: GrayImage): ByteArray = ByteArrayOutputStream().also { g.toBitmap().compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()

    private fun fromPng(b: ByteArray): GrayImage {
        val bmp = BitmapFactory.decodeByteArray(b, 0, b.size)
        return GrayImage.fromMat(Preprocessor.bitmapToGray(bmp))
    }

    /** Saves a capture under collect/<client>_<id>/<kind>/, kind = enroll | genuine | forgery. */
    fun saveTestSample(client: Client, kind: String, c: Capture) {
        val folder = client.name.trim().replace(Regex("""[^\p{L}\p{N}]+"""), "_").trim('_').ifBlank { "client" } + "_" + client.id
        val dir = File(File(ctx.getExternalFilesDir("collect"), folder), kind).apply { mkdirs() }
        val t = System.currentTimeMillis()
        File(dir, "${t}_raw.jpg").outputStream().use { c.raw.compress(Bitmap.CompressFormat.JPEG, 95, it) }
        File(dir, "${t}_proc.png").outputStream().use { c.preview.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    /**
     * End-to-end self-test of the demo scenario with assets/selftest (made by ml/scripts/make_selftest.py):
     * enroll A (3 photos of one signature) and B, then identify/verify new signatures and a forgery.
     * The two test clients are deleted afterwards. Returns a readable report.
     */
    fun selfTest(): String {
        fun img(n: String) = capture(ctx.assets.open("selftest/$n.png").use { BitmapFactory.decodeStream(it) })
        val sb = StringBuilder()
        val a = enroll("__selftest_A", "", (0 until 3).map { img("A_ref$it") })
        val b = enroll("__selftest_B", "", (0 until 3).map { img("B_ref$it") })
        try {
            sb.appendLine("threshold %.3f, vectors A=%d B=%d".format(threshold, refCount(a), refCount(b)))
            for ((name, expect) in listOf("A_new" to a, "A_forg" to -1L, "B_new" to b)) {
                val c = img(name)
                val top = identify(c.emb).first { it.client.id == a || it.client.id == b }
                val got = if (top.accepted) top.client.id else -1L
                val vA = verify(a, c.emb)
                sb.appendLine("%-7s identify=%s (score %.3f, %s)  verifyA=%s (%.3f)  %s  %d ms".format(
                    name, if (got == -1L) "unknown" else top.client.name, top.score, if (got == expect) "OK" else "WRONG",
                    if (vA.accepted) "MATCH" else "NO", vA.score, if ((name == "A_new") == vA.accepted) "OK" else "WRONG", c.ms))
            }
        } finally {
            delete(a); delete(b)
        }
        return sb.toString()
    }

    /** Demo data for screenshots (adb ... --ez demo true): three clients from the bundled test signatures and a few checks. */
    fun seedDemo() {
        if (clients.isNotEmpty()) return
        fun img(n: String) = capture(ctx.assets.open(n).use { BitmapFactory.decodeStream(it) })
        val a = enroll("Mariam Hassan", "ACC-20418", (0 until 3).map { img("selftest/A_ref$it.png") })
        val b = enroll("Omar Khaled", "ACC-20577", (0 until 3).map { img("selftest/B_ref$it.png") })
        enroll("Youssef Adel", "", (0 until 3).map { img("parity/p0$it.png") })
        val aNew = img("selftest/A_new.png"); val aForg = img("selftest/A_forg.png"); val bNew = img("selftest/B_new.png")
        logEvent("identify", identify(bNew.emb).firstOrNull())
        logEvent("verify", verify(a, aForg.emb))
        logEvent("verify", verify(b, bNew.emb))
        logEvent("verify", verify(a, aNew.emb))
    }

    /** Runs assets/parity/[*].png through the app pipeline; ml/scripts/parity_check.py compares with Python. */
    fun runParity(): File {
        val out = File(ctx.getExternalFilesDir(null), "parity").apply { mkdirs() }
        val res = JSONObject()
        for (name in ctx.assets.list("parity").orEmpty().filter { it.endsWith(".png") }.sorted()) {
            val bmp = ctx.assets.open("parity/$name").use { BitmapFactory.decodeStream(it) }
            val c = capture(bmp)
            File(out, name).outputStream().use { c.preview.compress(Bitmap.CompressFormat.PNG, 100, it) }
            res.put(name, JSONArray(c.emb.toList()))
        }
        File(out, "android_embeddings.json").writeText(res.toString())
        return out
    }
}
