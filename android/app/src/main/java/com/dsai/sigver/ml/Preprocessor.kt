package com.dsai.sigver.ml

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

class NoInkException(msg: String) : Exception(msg)

/** 8-bit gray image stored row-major. */
class GrayImage(val w: Int, val h: Int, val px: ByteArray) {
    operator fun get(i: Int): Int = px[i].toInt() and 0xFF

    fun toMat(): Mat = Mat(h, w, CvType.CV_8UC1).also { it.put(0, 0, px) }

    fun toBitmap(): Bitmap {
        val argb = IntArray(w * h) { val v = this[it]; (0xFF shl 24) or (v shl 16) or (v shl 8) or v }
        return Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
    }

    companion object {
        fun fromMat(m: Mat): GrayImage {
            val b = ByteArray(m.rows() * m.cols())
            m.get(0, 0, b)
            return GrayImage(m.cols(), m.rows(), b)
        }
    }
}

/**
 * Mirror of ml/sigver/preprocess.py, step by step. If you change anything here,
 * change it there too and re-run the parity test (Settings > Parity test).
 */
object Preprocessor {
    const val OUT_H = 160
    const val OUT_W = 320
    const val MAX_SIDE = 1024
    const val BG_KERNEL = 31
    const val OTSU_MAX = 220.0
    const val MIN_AREA_FRAC = 1e-5
    const val MAIN_FRAC = 0.02
    const val NEAR_FRAC = 0.10
    const val INK_PERCENTILE = 0.90
    const val CROP_MARGIN = 4
    const val LINE_FRAC = 0.25
    const val BORDER_FRAC = 0.06
    const val LONG_LINE_FRAC = 0.85
    const val LINE_THICK_FRAC = 0.012
    const val LINE_ISOLATION = 1.6
    const val RULED_FRAC = 0.8
    const val RULED_MIN_LINES = 3
    const val RULED_SPACING_TOL = 0.25
    const val RULED_PARALLEL = 0.05
    const val RULED_REMOVE_FRAC = 0.5
    const val RULED_GOOD_COLS = 0.6
    const val RULED_WEAK_COVER = 0.2
    const val RULED_MAX_GAP = 0.15
    const val RULED_SLOPE = 0.1
    const val RULED_MAX_RESID = 1.5
    const val CLUSTER_FRAC = 0.03
    const val EDGE_FRAC = 0.02

    /** Round half up, same as the Python spec's rnd(). */
    fun rnd(x: Double): Int = floor(x + 0.5).toInt()

    class Result(val inkCrop: GrayImage, val input: GrayImage)

    fun bitmapToGray(bmp: Bitmap): Mat {
        val rgba = Mat()
        Utils.bitmapToMat(bmp, rgba)
        val g = Mat()
        Imgproc.cvtColor(rgba, g, Imgproc.COLOR_RGBA2GRAY)
        rgba.release()
        return g
    }

    fun process(bmp: Bitmap): Result = process(bitmapToGray(bmp))

    /**
     * Suggested crop box (left, top, right, bottom in bitmap pixels) around the signature, for the crop screen.
     * Uses the same ink detection as process(), and always keeps only the main group of ink (so page edges,
     * binding holes and headers are left out of the suggestion). Null if no ink is found.
     */
    fun suggestBox(bmp: Bitmap): IntArray? = try {
        val gray = bitmapToGray(bmp)
        val g = limitSize(gray)
        val f = bmp.width.toDouble() / g.cols()
        val norm = flattenIllumination(g)
        val raw = inkMask(norm)
        val noBorder = removeBorderLines(raw)
        val (unruled, _) = removeRuledLines(noBorder)
        val box = signatureLineBox(unruled)
        listOf(gray, g, norm, raw, noBorder, unruled).distinct().forEach { it.release() }
        if (box == null) null else {
            val (x0, y0, x1, y1) = box
            val pad = 0.08 * max(x1 - x0, y1 - y0)
            intArrayOf(
                max(0, ((x0 - pad) * f).toInt()), max(0, ((y0 - pad) * f).toInt()),
                min(bmp.width, ((x1 + 1 + pad) * f).toInt()), min(bmp.height, ((y1 + 1 + pad) * f).toInt()),
            )
        }
    } catch (e: NoInkException) {
        null
    }

    /**
     * Crop suggestion only (not part of the model's preprocessing). Groups nearby ink, picks the main group
     * like mainCluster() and then adds the other groups on the same writing line, so a signature of two
     * separate words is kept whole. Groups on other lines (headers, binding holes) and very tall ones
     * (page edges, shadows) are left out. Returns (x0, y0, x1, y1) inclusive, or null if there is no ink.
     */
    private fun signatureLineBox(mask: Mat): IntArray? {
        val h = mask.rows(); val w = mask.cols()
        val maxT = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
        val mb = ByteArray(h * w); mask.get(0, 0, mb)
        val lab0M = Mat(); val st0M = Mat(); val c0 = Mat()
        val n0 = Imgproc.connectedComponentsWithStats(mask, lab0M, st0M, c0, 8, CvType.CV_32S)
        val st0 = IntArray(n0 * 5); st0M.get(0, 0, st0)
        val lab0 = IntArray(h * w); lab0M.get(0, 0, lab0)
        listOf(lab0M, st0M, c0).forEach { it.release() }
        val minArea = max(4.0, MIN_AREA_FRAC * h * w)
        // real strokes only: not flat (line leftovers) and not specks
        val keep = BooleanArray(n0) {
            it > 0 && st0[it * 5 + 4] >= minArea && st0[it * 5 + 3] > maxT && st0[it * 5 + 2] > maxT
        }
        val base = ByteArray(h * w) { if (keep[lab0[it]]) mb[it] else 0 }
        if (base.none { it.toInt() != 0 }) return null
        val k = max(3, rnd(CLUSTER_FRAC * max(h, w)))
        val baseM = matOf(base, h, w); val grown = Mat()
        Imgproc.dilate(baseM, grown, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(k.toDouble(), k.toDouble())))
        val labM = Mat(); val stM = Mat(); val c1 = Mat()
        val n = Imgproc.connectedComponentsWithStats(grown, labM, stM, c1, 8, CvType.CV_32S)
        val st = IntArray(n * 5); stM.get(0, 0, st)
        val lab = IntArray(h * w); labM.get(0, 0, lab)
        listOf(baseM, grown, labM, stM, c1).forEach { it.release() }
        val counts = LongArray(n)
        for (i in base.indices) if (base[i].toInt() != 0) counts[lab[i]]++
        val e = max(2, rnd(EDGE_FRAC * min(h, w)))
        var best = -1; var bestAny = -1
        for (i in 1 until n) {
            if (counts[i] == 0L) continue
            val x = st[i * 5]; val y = st[i * 5 + 1]; val cw = st[i * 5 + 2]; val ch = st[i * 5 + 3]
            if (bestAny < 0 || counts[i] > counts[bestAny]) bestAny = i
            val inside = x > e && y > e && x + cw < w - e && y + ch < h - e
            if (inside && (best < 0 || counts[i] > counts[best])) best = i
        }
        if (best < 0) best = bestAny
        // group boxes are grown by about k/2 on each side; work with the real ink extent
        val half = k / 2
        fun box(i: Int) = intArrayOf(st[i * 5] + half, st[i * 5 + 1] + half, st[i * 5] + st[i * 5 + 2] - 1 - half, st[i * 5 + 1] + st[i * 5 + 3] - 1 - half)
        val b = box(best)
        val bh = b[3] - b[1] + 1; val bw = b[2] - b[0] + 1
        val out = b.copyOf()
        for (i in 1 until n) {
            if (i == best || counts[i] == 0L) continue
            val c = box(i)
            val ch = c[3] - c[1] + 1
            val overlap = min(c[3], b[3]) - max(c[1], b[1]) + 1
            val gap = max(c[0] - b[2], b[0] - c[2])
            val sameLine = overlap >= 0.5 * min(ch, bh) && ch <= 2.5 * bh && gap <= bw
            if (sameLine && counts[i] >= 0.03 * counts[best]) {
                out[0] = min(out[0], c[0]); out[1] = min(out[1], c[1]); out[2] = max(out[2], c[2]); out[3] = max(out[3], c[3])
            }
        }
        // underlines and other thin strokes touching the signature (but not long printed lines)
        val ow = out[2] - out[0] + 1
        for (i in 1 until n0) {
            if (keep[i] || st0[i * 5 + 4] < minArea) continue
            val x0 = st0[i * 5]; val y0 = st0[i * 5 + 1]; val x1 = x0 + st0[i * 5 + 2] - 1; val y1 = y0 + st0[i * 5 + 3] - 1
            val touches = x1 >= out[0] && x0 <= out[2] && y1 >= out[1] && y0 <= out[3]
            if (touches && st0[i * 5 + 2] <= 1.5 * ow) {
                out[0] = min(out[0], x0); out[1] = min(out[1], y0); out[2] = max(out[2], x1); out[3] = max(out[3], y1)
            }
        }
        return out
    }

    /** gray: CV_8UC1 photo. Returns the ink crop (for enrollment augmentation) and the model input. */
    fun process(gray: Mat): Result {
        val crop = cropToInk(extractInk(gray))
        return Result(crop, fitCanvas(crop))
    }

    fun limitSize(gray: Mat): Mat {
        val h = gray.rows(); val w = gray.cols()
        val s = max(h, w)
        if (s <= MAX_SIDE) return gray
        val f = MAX_SIDE.toDouble() / s
        val out = Mat()
        Imgproc.resize(gray, out, Size(max(1, rnd(w * f)).toDouble(), max(1, rnd(h * f)).toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        return out
    }

    fun flattenIllumination(gray: Mat): Mat {
        val k = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(BG_KERNEL.toDouble(), BG_KERNEL.toDouble()))
        val bg = Mat()
        Imgproc.morphologyEx(gray, bg, Imgproc.MORPH_CLOSE, k)
        Core.max(bg, Scalar(1.0), bg)
        val norm = Mat()
        Core.divide(gray, bg, norm, 255.0)
        bg.release()
        return norm
    }

    fun inkMask(norm: Mat): Mat {
        val blur = Mat()
        Imgproc.GaussianBlur(norm, blur, Size(3.0, 3.0), 0.0)
        val tmp = Mat()
        val t = min(Imgproc.threshold(blur, tmp, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU), OTSU_MAX)
        val mask = Mat()
        Imgproc.threshold(blur, mask, t, 255.0, Imgproc.THRESH_BINARY_INV)
        blur.release(); tmp.release()
        return mask
    }

    /**
     * Remove thin, isolated, perfectly straight horizontal/vertical lines (box frames, paper or
     * table edges). Same rules as remove_border_lines in Python.
     */
    fun removeBorderLines(mask: Mat): Mat {
        val h = mask.rows(); val w = mask.cols()
        val b = max(2, rnd(BORDER_FRAC * min(h, w)))
        val maxT = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
        val out = Mat.zeros(h, w, CvType.CV_8UC1)
        for (horizontal in listOf(true, false)) {
            fun run(frac: Double): Mat {
                val k = if (horizontal) Size(max(15, rnd(frac * w)).toDouble(), 1.0) else Size(1.0, max(15, rnd(frac * h)).toDouble())
                val r = Mat()
                Imgproc.morphologyEx(mask, r, Imgproc.MORPH_OPEN, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, k))
                return r
            }
            val lines = run(LINE_FRAC)
            if (h - 2 * b > 0 && w - 2 * b > 0) lines.submat(b, h - b, b, w - b).setTo(Scalar(0.0))
            val long = run(LONG_LINE_FRAC)
            Core.bitwise_or(lines, long, lines)
            long.release()
            val labels = Mat(); val stats = Mat(); val cent = Mat()
            val n = Imgproc.connectedComponentsWithStats(lines, labels, stats, cent, 8, CvType.CV_32S)
            val st = IntArray(n * 5)
            stats.get(0, 0, st)
            val lut = ByteArray(n)
            for (i in 1 until n) {
                val x = st[i * 5 + Imgproc.CC_STAT_LEFT]; val y = st[i * 5 + Imgproc.CC_STAT_TOP]
                val cw = st[i * 5 + Imgproc.CC_STAT_WIDTH]; val ch = st[i * 5 + Imgproc.CC_STAT_HEIGHT]
                val area = st[i * 5 + Imgproc.CC_STAT_AREA]
                if ((if (horizontal) ch else cw) > maxT) continue
                val y0: Int; val y1: Int; val x0: Int; val x1: Int
                if (horizontal) { y0 = max(y - maxT, 0); y1 = min(y + ch + maxT, h); x0 = x; x1 = x + cw }
                else { y0 = y; y1 = y + ch; x0 = max(x - maxT, 0); x1 = min(x + cw + maxT, w) }
                val band = mask.submat(y0, y1, x0, x1)
                if (Core.countNonZero(band) <= LINE_ISOLATION * area) lut[i] = 255.toByte()
            }
            if (lut.any { it.toInt() != 0 }) {
                val lab = IntArray(h * w)
                labels.get(0, 0, lab)
                val sel = Mat(h, w, CvType.CV_8UC1)
                sel.put(0, 0, ByteArray(h * w) { lut[lab[it]] })
                Core.bitwise_or(out, sel, out)
                sel.release()
            }
            listOf(lines, labels, stats, cent).forEach { it.release() }
        }
        Imgproc.dilate(out, out, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)))
        val inv = Mat()
        Core.bitwise_not(out, inv)
        val res = Mat()
        Core.bitwise_and(mask, inv, res)
        out.release(); inv.release()
        return res
    }

    // ------------------------------------------------------------------ ruled paper (mirror of Python)

    /** A thin line: centre at column x is a + b*u + c*u*u with u = (x - xMid) / xScale, +-half px thick. */
    private class Band(val x0: Int, val x1: Int, val a: Double, val b: Double, val c: Double,
                       val xMid: Double, val xScale: Double, val half: Double)

    private class Chain { val xs = ArrayList<Int>(); val cs = ArrayList<Double>(); val ts = ArrayList<Int>() }

    /** Same as _line_bands in Python: m is h x w row-major, lines run along the rows. */
    private fun lineBands(m: ByteArray, h: Int, w: Int, maxT: Int, minLen: Double, minCover: Double): List<Band> {
        val maxGap = max(8, rnd(RULED_MAX_GAP * w))
        val chains = ArrayList<Chain>()
        var active = ArrayList<Int>()
        val ptC = ArrayList<Double>(); val ptL = ArrayList<Int>()
        for (x in 0 until w) {
            ptC.clear(); ptL.clear()
            var start = -1
            for (y in 0..h) {
                val on = y < h && m[y * w + x].toInt() != 0
                if (on && start < 0) start = y
                if (!on && start >= 0) {
                    val ln = y - start
                    if (ln <= maxT) { ptC.add((start + (y - 1)) / 2.0); ptL.add(ln) }
                    start = -1
                }
            }
            val still = ArrayList<Int>()
            for (ci in active) if (x - chains[ci].xs.last() <= maxGap) still.add(ci)
            active = still
            val used = HashSet<Int>()
            for (p in ptC.indices) {
                val c = ptC[p]
                var best = -1; var bestD = 0.0
                for (ci in active) {
                    if (ci in used) continue
                    val gap = x - chains[ci].xs.last()
                    val d = Math.abs(chains[ci].cs.last() - c)
                    if (d <= 1.5 + RULED_SLOPE * gap && (best < 0 || d < bestD)) { best = ci; bestD = d }
                }
                if (best < 0) {
                    val ch = Chain(); ch.xs.add(x); ch.cs.add(c); ch.ts.add(ptL[p])
                    chains.add(ch); active.add(chains.size - 1); used.add(chains.size - 1)
                } else {
                    chains[best].xs.add(x); chains[best].cs.add(c); chains[best].ts.add(ptL[p]); used.add(best)
                }
            }
        }
        val out = ArrayList<Band>()
        for (ch in chains) {
            val xs = ch.xs; val cs = ch.cs
            val span = xs.last() - xs[0] + 1
            if (span < minLen || xs.size < minCover * span) continue
            val xMid = xs[0] + (span - 1) / 2.0
            val xScale = max(span / 2.0, 1.0)
            val s = DoubleArray(5); val r = DoubleArray(3)
            for (i in xs.indices) {
                val u = (xs[i] - xMid) / xScale
                var pw = 1.0
                for (k in 0 until 5) {
                    s[k] += pw
                    if (k < 3) r[k] += pw * cs[i]
                    pw *= u
                }
            }
            val sol = solve3(arrayOf(doubleArrayOf(s[0], s[1], s[2]), doubleArrayOf(s[1], s[2], s[3]), doubleArrayOf(s[2], s[3], s[4])), r)
                ?: continue
            val a = sol[0]; val b = sol[1]; val c = sol[2]
            val res = DoubleArray(xs.size) {
                val u = (xs[it] - xMid) / xScale
                Math.abs(cs[it] - (a + b * u + c * u * u))
            }
            res.sort()
            if (res[res.size / 2] > RULED_MAX_RESID) continue
            val ts = ch.ts.sorted()
            val t = ts[ts.size / 2]
            out.add(Band(xs[0], xs.last() + 1, a, b, c, xMid, xScale, t / 2.0 + 1.0))
        }
        return out
    }

    /** Gaussian elimination with partial pivoting (same as _solve3 in Python). */
    private fun solve3(m: Array<DoubleArray>, r: DoubleArray): DoubleArray? {
        val a = Array(3) { i -> doubleArrayOf(m[i][0], m[i][1], m[i][2], r[i]) }
        for (col in 0 until 3) {
            var piv = col
            for (k in col + 1 until 3) if (Math.abs(a[k][col]) > Math.abs(a[piv][col])) piv = k
            if (Math.abs(a[piv][col]) < 1e-12) return null
            val tmp = a[col]; a[col] = a[piv]; a[piv] = tmp
            for (k in col + 1 until 3) {
                val f = a[k][col] / a[col][col]
                for (j in col until 4) a[k][j] -= f * a[col][j]
            }
        }
        val x = DoubleArray(3)
        for (k in 2 downTo 0) {
            var sum = 0.0
            for (j in k + 1 until 3) sum += a[k][j] * x[j]
            x[k] = (a[k][3] - sum) / a[k][k]
        }
        return x
    }

    private fun eraseBands(m: ByteArray, h: Int, w: Int, bands: List<Band>): ByteArray {
        val rm = ByteArray(h * w)
        for (bd in bands) for (x in bd.x0 until bd.x1) {
            val u = (x - bd.xMid) / bd.xScale
            val yc = bd.a + bd.b * u + bd.c * u * u
            val lo = max(rnd(yc - bd.half), 0); val hi = min(rnd(yc + bd.half), h - 1)
            for (y in lo..hi) rm[y * w + x] = m[y * w + x]
        }
        return rm
    }

    private fun isRuled(bands: List<Band>, w: Int, maxT: Int): Boolean {
        if (bands.size < RULED_MIN_LINES) return false
        val xc = (w - 1) / 2.0
        val lines = bands.map { bd ->
            val u = (xc - bd.xMid) / bd.xScale
            Pair(bd.a + bd.b * u + bd.c * u * u, (bd.b + 2 * bd.c * u) / bd.xScale)
        }.sortedWith(compareBy<Pair<Double, Double>>({ it.first }, { it.second }))
        val slopes = lines.map { it.second }.sorted()
        val medSlope = slopes[slopes.size / 2]
        val ys = lines.filter { Math.abs(it.second - medSlope) <= RULED_PARALLEL }.map { it.first }
        if (ys.size < RULED_MIN_LINES) return false
        val gaps = DoubleArray(ys.size - 1) { ys[it + 1] - ys[it] }
        val g = gaps.sorted()[gaps.size / 2]
        if (g < 2 * maxT) return false
        var good = 0
        for (i in ys.indices) {
            var ok = false
            for (j in intArrayOf(i - 1, i)) if (j >= 0 && j < gaps.size && Math.abs(gaps[j] - g) <= RULED_SPACING_TOL * g) ok = true
            if (ok) good++
        }
        return good >= RULED_MIN_LINES
    }

    private fun transpose(m: ByteArray, h: Int, w: Int): ByteArray {
        val t = ByteArray(h * w)
        for (y in 0 until h) for (x in 0 until w) t[x * h + y] = m[y * w + x]
        return t
    }

    private fun matOf(b: ByteArray, h: Int, w: Int): Mat = Mat(h, w, CvType.CV_8UC1).also { it.put(0, 0, b) }

    /** Same as remove_ruled_lines in Python. Returns the new mask and whether the page is ruled. */
    fun removeRuledLines(mask: Mat): Pair<Mat, Boolean> {
        val h = mask.rows(); val w = mask.cols()
        val maxT = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
        val mb = ByteArray(h * w); mask.get(0, 0, mb)
        if (!isRuled(lineBands(mb, h, w, maxT, RULED_FRAC * w, RULED_GOOD_COLS), w, maxT)) return Pair(mask, false)
        val rmH = matOf(eraseBands(mb, h, w, lineBands(mb, h, w, maxT, RULED_REMOVE_FRAC * w, RULED_WEAK_COVER)), h, w)
        val mt = transpose(mb, h, w)  // w rows x h cols
        val rmVt = eraseBands(mt, w, h, lineBands(mt, w, h, maxT, RULED_REMOVE_FRAC * h, RULED_WEAK_COVER))
        val rmV = matOf(transpose(rmVt, w, h), h, w)
        val removed = Mat(); Core.bitwise_or(rmH, rmV, removed)
        val notRemoved = Mat(); Core.bitwise_not(removed, notRemoved)
        val left = Mat(); Core.bitwise_and(mask, notRemoved, left)
        val k = (2 * maxT + 1).toDouble()
        val fillH = Mat(); Imgproc.morphologyEx(left, fillH, Imgproc.MORPH_CLOSE, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, k)))
        val fillV = Mat(); Imgproc.morphologyEx(left, fillV, Imgproc.MORPH_CLOSE, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(k, 1.0)))
        Core.bitwise_and(rmH, fillH, fillH)
        Core.bitwise_and(rmV, fillV, fillV)
        Core.bitwise_or(fillH, fillV, fillH)
        val out = Mat(); Core.bitwise_or(left, fillH, out)
        listOf(rmH, rmV, removed, notRemoved, left, fillH, fillV).forEach { it.release() }
        return Pair(out, true)
    }

    /** Same as main_cluster in Python: keep only the signature on a printed page. */
    fun mainCluster(mask: Mat): Mat {
        val h = mask.rows(); val w = mask.cols()
        val maxT = max(4, rnd(LINE_THICK_FRAC * max(h, w)))
        val mb = ByteArray(h * w); mask.get(0, 0, mb)
        val lab0M = Mat(); val st0M = Mat(); val c0 = Mat()
        val n0 = Imgproc.connectedComponentsWithStats(mask, lab0M, st0M, c0, 8, CvType.CV_32S)
        val st0 = IntArray(n0 * 5); st0M.get(0, 0, st0)
        val lab0 = IntArray(h * w); lab0M.get(0, 0, lab0)
        listOf(lab0M, st0M, c0).forEach { it.release() }
        val flat = BooleanArray(n0) { it > 0 && (st0[it * 5 + Imgproc.CC_STAT_HEIGHT] <= maxT || st0[it * 5 + Imgproc.CC_STAT_WIDTH] <= maxT) }
        val base = ByteArray(h * w) { if (flat[lab0[it]]) 0 else mb[it] }
        if (base.none { it.toInt() != 0 }) return mask
        val k = max(3, rnd(CLUSTER_FRAC * max(h, w))).toDouble()
        val baseM = matOf(base, h, w)
        val grown = Mat()
        Imgproc.dilate(baseM, grown, Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(k, k)))
        val labM = Mat(); val stM = Mat(); val c1 = Mat()
        val n = Imgproc.connectedComponentsWithStats(grown, labM, stM, c1, 8, CvType.CV_32S)
        val st = IntArray(n * 5); stM.get(0, 0, st)
        val lab = IntArray(h * w); labM.get(0, 0, lab)
        listOf(baseM, grown, labM, stM, c1).forEach { it.release() }
        val counts = LongArray(n)
        for (i in base.indices) if (base[i].toInt() != 0) counts[lab[i]]++
        val e = max(2, rnd(EDGE_FRAC * min(h, w)))
        var best = -1; var bestAny = -1
        for (i in 1 until n) {
            if (counts[i] == 0L) continue
            val x = st[i * 5]; val y = st[i * 5 + 1]; val cw = st[i * 5 + 2]; val ch = st[i * 5 + 3]
            if (bestAny < 0 || counts[i] > counts[bestAny]) bestAny = i
            val inside = x > e && y > e && x + cw < w - e && y + ch < h - e
            if (inside && (best < 0 || counts[i] > counts[best])) best = i
        }
        if (best < 0) best = bestAny
        val bx = st[best * 5]; val by = st[best * 5 + 1]; val bw = st[best * 5 + 2]; val bh = st[best * 5 + 3]
        val keepFlat = BooleanArray(n0) {
            flat[it] && st0[it * 5] >= bx && st0[it * 5 + 1] >= by &&
                st0[it * 5] + st0[it * 5 + 2] <= bx + bw && st0[it * 5 + 1] + st0[it * 5 + 3] <= by + bh
        }
        val out = ByteArray(h * w) {
            if ((lab[it] == best && base[it].toInt() != 0) || keepFlat[lab0[it]]) 255.toByte() else 0
        }
        return matOf(out, h, w)
    }

    /** Returns the cleaned mask as a byte array (0 or 255). */
    fun cleanMask(mask: Mat): ByteArray {
        val h = mask.rows(); val w = mask.cols()
        val labels = Mat(); val stats = Mat(); val cent = Mat()
        val n = Imgproc.connectedComponentsWithStats(mask, labels, stats, cent, 8, CvType.CV_32S)
        if (n <= 1) throw NoInkException("no ink found")
        val st = IntArray(n * 5)
        stats.get(0, 0, st)
        fun s(i: Int, c: Int) = st[i * 5 + c]
        val minArea = max(4.0, MIN_AREA_FRAC * h * w)
        val keep = BooleanArray(n) { it > 0 && s(it, Imgproc.CC_STAT_AREA) >= minArea }
        if (keep.none { it }) throw NoInkException("only specks found")
        var total = 0L
        for (i in 1 until n) if (keep[i]) total += s(i, Imgproc.CC_STAT_AREA)
        val main = BooleanArray(n) { keep[it] && s(it, Imgproc.CC_STAT_AREA) >= MAIN_FRAC * total }
        if (main.none { it }) keep.copyInto(main) // ink broken into many tiny pieces (same as Python)
        var x0 = Int.MAX_VALUE; var y0 = Int.MAX_VALUE; var x1 = Int.MIN_VALUE; var y1 = Int.MIN_VALUE
        for (i in 1 until n) if (main[i]) {
            x0 = min(x0, s(i, Imgproc.CC_STAT_LEFT)); y0 = min(y0, s(i, Imgproc.CC_STAT_TOP))
            x1 = max(x1, s(i, Imgproc.CC_STAT_LEFT) + s(i, Imgproc.CC_STAT_WIDTH))
            y1 = max(y1, s(i, Imgproc.CC_STAT_TOP) + s(i, Imgproc.CC_STAT_HEIGHT))
        }
        val pad = NEAR_FRAC * max(x1 - x0, y1 - y0)
        val lut = ByteArray(n)
        for (i in 1 until n) {
            if (!keep[i]) continue
            val cx = s(i, Imgproc.CC_STAT_LEFT) + s(i, Imgproc.CC_STAT_WIDTH) / 2.0
            val cy = s(i, Imgproc.CC_STAT_TOP) + s(i, Imgproc.CC_STAT_HEIGHT) / 2.0
            val near = cx >= x0 - pad && cx <= x1 + pad && cy >= y0 - pad && cy <= y1 + pad
            if (main[i] || near) lut[i] = 255.toByte()
        }
        val lab = IntArray(h * w)
        labels.get(0, 0, lab)
        labels.release(); stats.release(); cent.release()
        return ByteArray(h * w) { lut[lab[it]] }
    }

    fun inkImage(norm: Mat, mask: ByteArray): GrayImage {
        val h = norm.rows(); val w = norm.cols()
        val nb = ByteArray(h * w)
        norm.get(0, 0, nb)
        val ink = IntArray(h * w)
        val hist = LongArray(256)
        for (i in ink.indices) {
            if (mask[i].toInt() != 0) {
                val v = 255 - (nb[i].toInt() and 0xFF)
                ink[i] = v
                hist[v]++
            }
        }
        var cum = 0L
        val totalInk = hist.sum()
        val target = INK_PERCENTILE * totalInk
        var p = 255
        for (v in 0 until 256) {
            cum += hist[v]
            if (cum >= target) { p = v; break }
        }
        p = max(p, 1)
        val out = ByteArray(h * w)
        for (i in ink.indices) if (mask[i].toInt() != 0) out[i] = min(ink[i] * 255 / p, 255).toByte()
        return GrayImage(w, h, out)
    }

    fun extractInk(gray: Mat): GrayImage {
        val g = limitSize(gray)
        val norm = flattenIllumination(g)
        val raw = inkMask(norm)
        val noBorder = removeBorderLines(raw)
        raw.release()
        val (unruled, ruled) = removeRuledLines(noBorder)
        if (unruled !== noBorder) noBorder.release()
        val mask = if (ruled) mainCluster(unruled).also { if (it !== unruled) unruled.release() } else unruled
        val clean = cleanMask(mask)
        mask.release()
        val ink = inkImage(norm, clean)
        norm.release()
        return ink
    }

    fun cropToInk(ink: GrayImage): GrayImage {
        var x0 = Int.MAX_VALUE; var y0 = Int.MAX_VALUE; var x1 = -1; var y1 = -1
        for (y in 0 until ink.h) for (x in 0 until ink.w) {
            if (ink.px[y * ink.w + x].toInt() != 0) {
                if (x < x0) x0 = x; if (x > x1) x1 = x
                if (y < y0) y0 = y; if (y > y1) y1 = y
            }
        }
        if (x1 < 0) throw NoInkException("empty ink image")
        val cx0 = max(x0 - CROP_MARGIN, 0); val cx1 = min(x1 + 1 + CROP_MARGIN, ink.w)
        val cy0 = max(y0 - CROP_MARGIN, 0); val cy1 = min(y1 + 1 + CROP_MARGIN, ink.h)
        val cw = cx1 - cx0; val ch = cy1 - cy0
        val out = ByteArray(cw * ch)
        for (y in 0 until ch) System.arraycopy(ink.px, (y + cy0) * ink.w + cx0, out, y * cw, cw)
        return GrayImage(cw, ch, out)
    }

    fun fitCanvas(crop: GrayImage, outH: Int = OUT_H, outW: Int = OUT_W): GrayImage {
        val f = min(outW.toDouble() / crop.w, outH.toDouble() / crop.h)
        val nw = max(1, rnd(crop.w * f)); val nh = max(1, rnd(crop.h * f))
        val src = crop.toMat()
        val small = Mat()
        Imgproc.resize(src, small, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val sb = ByteArray(nw * nh)
        small.get(0, 0, sb)
        src.release(); small.release()
        val out = ByteArray(outW * outH)
        val x = (outW - nw) / 2; val y = (outH - nh) / 2
        for (r in 0 until nh) System.arraycopy(sb, r * nw, out, (r + y) * outW + x, nw)
        return GrayImage(outW, outH, out)
    }
}
