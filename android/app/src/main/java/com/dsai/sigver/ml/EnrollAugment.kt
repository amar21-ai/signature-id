package com.dsai.sigver.ml

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Enrollment augmentation, same idea as augment.enrollment_views in Python:
 * mild elastic distortion + small affine + sometimes stroke width change.
 * The doctor enrolls 3 photos of ONE signature, so these extra views add the
 * natural variation that a new signing will have.
 */
object EnrollAugment {

    fun views(ink: GrayImage, n: Int, rnd: Random = Random(42)): List<GrayImage> {
        val out = ArrayList<GrayImage>(n)
        repeat(n) {
            val m0 = ink.toMat()
            val m1 = elastic(m0, rnd, rnd.u(0.008, 0.02) * max(m0.rows(), m0.cols()))
            val m2 = affine(m1, rnd, rotDeg = 4.0, scale = 0.95 to 1.05, aspect = 0.95 to 1.05, shear = 0.06)
            val m = if (rnd.nextDouble() < 0.3) strokeWidth(m2, rnd) else m2
            m0.release(); m1.release()
            if (m !== m2) m2.release()
            try {
                out += Preprocessor.fitCanvas(Preprocessor.cropToInk(GrayImage.fromMat(m)))
            } catch (_: NoInkException) {
            }
            m.release()
        }
        return out
    }

    private fun Random.u(a: Double, b: Double) = a + (b - a) * nextDouble()

    private fun elastic(src: Mat, rnd: Random, alpha: Double): Mat {
        val h = src.rows(); val w = src.cols()
        val sigma = rnd.u(0.06, 0.12) * max(h, w)
        fun field(): Mat {
            val f = Mat(h, w, CvType.CV_32F)
            val arr = FloatArray(h * w) { (rnd.nextDouble() * 2 - 1).toFloat() }
            f.put(0, 0, arr)
            Imgproc.GaussianBlur(f, f, Size(0.0, 0.0), sigma)
            val mm = Core.minMaxLoc(f)
            val m = max(abs(mm.minVal), abs(mm.maxVal)) + 1e-6
            Core.multiply(f, Scalar(alpha / m), f)
            return f
        }
        val dx = field(); val dy = field()
        val mapX = Mat(h, w, CvType.CV_32F); val mapY = Mat(h, w, CvType.CV_32F)
        val gx = FloatArray(h * w); val gy = FloatArray(h * w)
        for (y in 0 until h) for (x in 0 until w) { gx[y * w + x] = x.toFloat(); gy[y * w + x] = y.toFloat() }
        mapX.put(0, 0, gx); mapY.put(0, 0, gy)
        Core.add(mapX, dx, mapX); Core.add(mapY, dy, mapY)
        val out = Mat()
        Imgproc.remap(src, out, mapX, mapY, Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0))
        listOf(dx, dy, mapX, mapY).forEach { it.release() }
        return out
    }

    private fun affine(src: Mat, rnd: Random, rotDeg: Double, scale: Pair<Double, Double>, aspect: Pair<Double, Double>, shear: Double): Mat {
        val h = src.rows().toDouble(); val w = src.cols().toDouble()
        val a = Math.toRadians(rnd.u(-rotDeg, rotDeg))
        val s = rnd.u(scale.first, scale.second)
        val r = rnd.u(aspect.first, aspect.second)
        val sh = rnd.u(-shear, shear)
        val sx = s * sqrt(r); val sy = s / sqrt(r)
        // M = R * Shear * diag(sx, sy)
        val m00 = cos(a) * sx; val m01 = (cos(a) * sh - sin(a)) * sy
        val m10 = sin(a) * sx; val m11 = (sin(a) * sh + cos(a)) * sy
        val xs = doubleArrayOf(0.0, w, 0.0, w); val ys = doubleArrayOf(0.0, 0.0, h, h)
        var mnx = Double.MAX_VALUE; var mny = Double.MAX_VALUE; var mxx = -Double.MAX_VALUE; var mxy = -Double.MAX_VALUE
        for (i in 0 until 4) {
            val tx = m00 * xs[i] + m01 * ys[i]; val ty = m10 * xs[i] + m11 * ys[i]
            mnx = min(mnx, tx); mny = min(mny, ty); mxx = max(mxx, tx); mxy = max(mxy, ty)
        }
        val M = Mat(2, 3, CvType.CV_64F)
        M.put(0, 0, m00, m01, -mnx, m10, m11, -mny)
        val out = Mat()
        Imgproc.warpAffine(src, out, M, Size(max(1.0, ceil(mxx - mnx)), max(1.0, ceil(mxy - mny))),
            Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0))
        M.release()
        return out
    }

    private fun strokeWidth(src: Mat, rnd: Random): Mat {
        val k = max(2, Preprocessor.rnd(max(src.rows(), src.cols()) / 200.0)).toDouble()
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(k, k))
        val out = Mat()
        if (rnd.nextDouble() < 0.5) {
            Imgproc.dilate(src, out, kernel)
            return out
        }
        Imgproc.erode(src, out, kernel)
        return if (Core.countNonZero(out) > 0.5 * Core.countNonZero(src)) out else src
    }
}
