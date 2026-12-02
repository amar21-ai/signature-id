package com.dsai.sigver.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.sqrt

/** model_config.json written by ml/sigver/export.py */
data class ModelConfig(
    val modelFile: String,
    val version: String,
    val inputH: Int,
    val inputW: Int,
    val embDim: Int,
    val threshold: Float,
    val thresholdStrict: Float,
    val calibA: Float,
    val calibB: Float,
    val enrollAugViews: Int,
    val enrollMinRefSim: Float,
    val score: String = "max",   // "max": closest reference, "proto": normalised mean of the references
) {
    /** Score -> probability of "same person" (logistic calibration fitted on validation writers). */
    fun confidence(score: Float): Float = (1.0 / (1.0 + exp(-(calibA * score + calibB).toDouble()))).toFloat()

    companion object {
        fun load(ctx: Context): ModelConfig {
            val j = JSONObject(ctx.assets.open("model_config.json").bufferedReader().readText())
            return ModelConfig(
                j.getString("model_file"), j.getString("model_version"), j.getInt("input_h"), j.getInt("input_w"),
                j.getInt("emb_dim"), j.getDouble("threshold").toFloat(), j.getDouble("threshold_strict").toFloat(),
                j.getDouble("calib_a").toFloat(), j.getDouble("calib_b").toFloat(), j.getInt("enroll_aug_views"),
                j.getDouble("enroll_min_ref_sim").toFloat(), j.optString("score", "max"),
            )
        }
    }
}

/** Runs the ONNX student network. Input: preprocessed 160x320 image. Output: L2-normalized embedding. */
class Embedder(ctx: Context, val config: ModelConfig) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        require(config.inputH == Preprocessor.OUT_H && config.inputW == Preprocessor.OUT_W) { "model input size mismatch" }
        val bytes = ctx.assets.open(config.modelFile).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
        }
        session = env.createSession(bytes, opts)
    }

    @Synchronized
    fun embed(img: GrayImage): FloatArray {
        val n = img.w * img.h
        val buf = FloatBuffer.allocate(n)
        for (i in 0 until n) buf.put(img[i] / 255f)
        buf.rewind()
        OnnxTensor.createTensor(env, buf, longArrayOf(1, 1, img.h.toLong(), img.w.toLong())).use { t ->
            session.run(mapOf("image" to t)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val e = (out[0].value as Array<FloatArray>)[0]
                return normalize(e)
            }
        }
    }

    override fun close() = session.close()

    companion object {
        fun normalize(e: FloatArray): FloatArray {
            var s = 0f
            for (v in e) s += v * v
            val n = sqrt(s).coerceAtLeast(1e-12f)
            return FloatArray(e.size) { e[it] / n }
        }

        fun dot(a: FloatArray, b: FloatArray): Float {
            var s = 0f
            for (i in a.indices) s += a[i] * b[i]
            return s
        }
    }
}


/**
 * Speed test: times every .onnx file in <external files>/bench (adb push them there).
 * Start with: adb shell am start -n com.dsai.sigver/.MainActivity --ez bench true  (results in logcat tag SigBench)
 */
object Bench {
    fun run(ctx: Context, runs: Int = 20): String {
        val dir = java.io.File(ctx.getExternalFilesDir(null), "bench")
        val env = OrtEnvironment.getEnvironment()
        val sb = StringBuilder()
        val input = FloatArray(Preprocessor.OUT_H * Preprocessor.OUT_W) { if (it % 7 == 0) 1f else 0f }
        val shape = longArrayOf(1, 1, Preprocessor.OUT_H.toLong(), Preprocessor.OUT_W.toLong())
        for (f in dir.listFiles().orEmpty().filter { it.name.endsWith(".onnx") }.sortedBy { it.name }) {
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
            }
            val t0 = System.nanoTime()
            env.createSession(f.absolutePath, opts).use { sess ->
                val load = (System.nanoTime() - t0) / 1_000_000
                val times = ArrayList<Double>()
                repeat(runs + 3) { i ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { t ->
                        val s = System.nanoTime()
                        sess.run(mapOf(sess.inputNames.first() to t)).use { }
                        if (i >= 3) times += (System.nanoTime() - s) / 1e6  // first runs are warm-up
                    }
                }
                times.sort()
                sb.appendLine("%s  %.1f MB  load %d ms  median %.0f ms  worst %.0f ms".format(
                    java.util.Locale.US, f.name, f.length() / 1048576.0, load, times[times.size / 2], times.last()))
            }
        }
        return sb.toString()
    }
}
