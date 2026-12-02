package com.dsai.sigver.ui

import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.RotateRight
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.FileProvider
import com.dsai.sigver.MainViewModel
import com.dsai.sigver.data.Capture
import kotlinx.coroutines.launch
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class CaptureLauncher(val camera: () -> Unit, val pick: () -> Unit, val busy: Boolean)

/**
 * Camera (the phone's own camera app) or gallery -> crop screen -> onBitmap(cropped photo).
 * The crop screen starts with a box around the signature found by the preprocessing, the user can adjust it.
 * Only the cropped part reaches the model, so page edges, binding holes, shadows and headers are left out.
 */
@Composable
fun rememberCapture(vm: MainViewModel, onBitmap: (Bitmap) -> Unit): CaptureLauncher {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var pending by remember { mutableStateOf<Bitmap?>(null) }
    var loading by remember { mutableStateOf(false) }
    var shotUri by remember { mutableStateOf<Uri?>(null) }

    fun open(uri: Uri) = scope.launch {
        loading = true
        vm.loadBitmap(uri).onSuccess { pending = it }
        loading = false
    }

    val cameraLauncher = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        val u = shotUri
        if (ok && u != null) open(u)
    }
    val pickLauncher = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let { open(it) } }

    pending?.let { bmp ->
        CropDialog(vm, bmp, onCancel = { pending = null }, onDone = { cropped -> pending = null; onBitmap(cropped) })
    }

    return CaptureLauncher(
        camera = {
            val dir = File(ctx.cacheDir, "shots").apply { mkdirs() }
            dir.listFiles()?.forEach { it.delete() }  // keep only the latest photo
            val f = File(dir, "shot_${System.currentTimeMillis()}.jpg")
            val u = FileProvider.getUriForFile(ctx, "com.dsai.sigver.fileprovider", f)
            shotUri = u
            cameraLauncher.launch(u)
        },
        pick = { pickLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
        busy = loading,
    )
}

@Composable
fun CaptureButtons(launcher: CaptureLauncher, enabled: Boolean = true, scanLabel: String = "Take photo") {
    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
        PrimaryButton(scanLabel, launcher.camera, Modifier.weight(1f), enabled = enabled && !launcher.busy, icon = Icons.Default.PhotoCamera)
        SecondaryButton("Gallery", launcher.pick, enabled = enabled && !launcher.busy, icon = Icons.Default.PhotoLibrary)
    }
}

/** Crop box in bitmap pixels. */
private data class Box4(val l: Float, val t: Float, val r: Float, val b: Float)

@Composable
private fun CropDialog(vm: MainViewModel, original: Bitmap, onCancel: () -> Unit, onDone: (Bitmap) -> Unit) {
    var bmp by remember { mutableStateOf(original) }
    var box by remember { mutableStateOf<Box4?>(null) }
    var found by remember { mutableStateOf(true) }

    // suggested box (recomputed after a rotation)
    LaunchedEffect(bmp) {
        box = null
        val s = vm.suggestBox(bmp)
        found = s != null
        box = if (s != null) Box4(s[0].toFloat(), s[1].toFloat(), s[2].toFloat(), s[3].toFloat())
        else Box4(bmp.width * 0.1f, bmp.height * 0.3f, bmp.width * 0.9f, bmp.height * 0.7f)
    }

    Dialog(onDismissRequest = onCancel, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Column(
            Modifier.fillMaxSize().background(Color(0xFF0E1513)).padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                if (found) "Adjust the box around the signature only" else "No signature found. Drag the box around it.",
                color = Color.White, style = MaterialTheme.typography.titleMedium,
            )
            Text("Leave out page edges, holes, printed text and other writing.", color = Color(0xFFBDBDBD))
            BoxWithConstraints(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                val density = LocalDensity.current
                val areaW = with(density) { maxWidth.toPx() }
                val areaH = with(density) { maxHeight.toPx() }
                val s = min(areaW / bmp.width, areaH / bmp.height)
                val dispW = bmp.width * s; val dispH = bmp.height * s
                val ox = (areaW - dispW) / 2f; val oy = (areaH - dispH) / 2f
                Image(bmp.asImageBitmap(), null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
                val cur = box
                if (cur == null) {
                    CircularProgressIndicator()
                } else {
                    val handle = with(density) { 36.dp.toPx() }
                    Canvas(
                        Modifier.fillMaxSize().pointerInput(bmp) {
                            var mode = 0  // 0 none, 1 move, 2..5 corners tl tr bl br
                            detectDragGestures(
                                onDragStart = { p ->
                                    val b = box
                                    mode = if (b == null) 0 else {
                                        val l = ox + b.l * s; val t = oy + b.t * s; val r = ox + b.r * s; val bt = oy + b.b * s
                                        fun near(x: Float, y: Float) = abs(p.x - x) < handle && abs(p.y - y) < handle
                                        when {
                                            near(l, t) -> 2; near(r, t) -> 3; near(l, bt) -> 4; near(r, bt) -> 5
                                            p.x in l..r && p.y in t..bt -> 1
                                            else -> 0
                                        }
                                    }
                                },
                                onDrag = { change, d ->
                                    change.consume()
                                    val b = box ?: Box4(0f, 0f, 1f, 1f).also { mode = 0 }
                                    val dx = d.x / s; val dy = d.y / s
                                    val minSide = 0.05f * max(bmp.width, bmp.height)
                                    val w = bmp.width.toFloat(); val h = bmp.height.toFloat()
                                    box = when (mode) {
                                        1 -> {
                                            val mx = dx.coerceIn(-b.l, w - b.r); val my = dy.coerceIn(-b.t, h - b.b)
                                            Box4(b.l + mx, b.t + my, b.r + mx, b.b + my)
                                        }
                                        2 -> b.copy(l = (b.l + dx).coerceIn(0f, b.r - minSide), t = (b.t + dy).coerceIn(0f, b.b - minSide))
                                        3 -> b.copy(r = (b.r + dx).coerceIn(b.l + minSide, w), t = (b.t + dy).coerceIn(0f, b.b - minSide))
                                        4 -> b.copy(l = (b.l + dx).coerceIn(0f, b.r - minSide), b = (b.b + dy).coerceIn(b.t + minSide, h))
                                        5 -> b.copy(r = (b.r + dx).coerceIn(b.l + minSide, w), b = (b.b + dy).coerceIn(b.t + minSide, h))
                                        else -> box
                                    }
                                },
                            )
                        },
                    ) {
                        val l = ox + cur.l * s; val t = oy + cur.t * s; val r = ox + cur.r * s; val bt = oy + cur.b * s
                        val shade = Color(0x99000000)
                        drawRect(shade, Offset(ox, oy), Size(dispW, t - oy))
                        drawRect(shade, Offset(ox, bt), Size(dispW, oy + dispH - bt))
                        drawRect(shade, Offset(ox, t), Size(l - ox, bt - t))
                        drawRect(shade, Offset(r, t), Size(ox + dispW - r, bt - t))
                        drawRect(Color(0xFF83D5C6), Offset(l, t), Size(r - l, bt - t), style = Stroke(3.dp.toPx()))
                        for ((x, y) in listOf(l to t, r to t, l to bt, r to bt)) drawCircle(Color(0xFF83D5C6), 9.dp.toPx(), Offset(x, y))
                    }
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onCancel) { Text("Cancel", color = Color.White) }
                OutlinedButton(
                    onClick = { bmp = rotate90(bmp) },
                    colors = androidx.compose.material3.ButtonDefaults.outlinedButtonColors(contentColor = Color.White),
                ) { Icon(Icons.Default.RotateRight, null); Text(" Rotate") }
                Button(
                    onClick = onClick@{
                        val b = box ?: return@onClick
                        val l = b.l.toInt().coerceIn(0, bmp.width - 1); val t = b.t.toInt().coerceIn(0, bmp.height - 1)
                        val w = (b.r.toInt() - l).coerceIn(1, bmp.width - l); val h = (b.b.toInt() - t).coerceIn(1, bmp.height - t)
                        onDone(Bitmap.createBitmap(bmp, l, t, w, h))
                    },
                    enabled = box != null,
                    modifier = Modifier.weight(1f),
                ) { Text("Use") }
            }
        }
    }
}

private fun rotate90(b: Bitmap): Bitmap = Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { postRotate(90f) }, true)
