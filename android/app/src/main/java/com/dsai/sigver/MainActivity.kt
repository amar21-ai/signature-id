package com.dsai.sigver

import android.app.Application
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.dsai.sigver.data.Capture
import com.dsai.sigver.data.Client
import com.dsai.sigver.data.Event
import com.dsai.sigver.data.SignatureEngine
import com.dsai.sigver.ml.NoInkException
import com.dsai.sigver.ui.AppRoot
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        // opening screen: animated logo; stays until the model is loaded and the animation has played
        val splash = installSplashScreen()
        val shownAt = android.os.SystemClock.uptimeMillis()
        super.onCreate(savedInstanceState)
        val model = androidx.lifecycle.ViewModelProvider(this)[MainViewModel::class.java]
        splash.setKeepOnScreenCondition {
            (model.engine == null && model.initError == null) || android.os.SystemClock.uptimeMillis() - shownAt < 1150
        }
        splash.setOnExitAnimationListener { p ->
            p.view.animate().alpha(0f).setDuration(260L).withEndAction { p.remove() }.start()
        }
        enableEdgeToEdge()  // draw behind the status bar, the pages handle the insets
        // adb shell am start -n com.dsai.sigver/.MainActivity --ez parity true  -> runs the parity test at start
        if (intent?.getBooleanExtra("parity", false) == true) {
            androidx.lifecycle.ViewModelProvider(this)[MainViewModel::class.java].runParityWhenReady = true
        }
        if (intent?.getBooleanExtra("bench", false) == true) {
            Thread {
                com.dsai.sigver.ml.Bench.run(applicationContext).lines().forEach { android.util.Log.i("SigBench", it) }
                android.util.Log.i("SigBench", "bench done")
            }.start()
        }
        if (intent?.getBooleanExtra("demo", false) == true) {
            androidx.lifecycle.ViewModelProvider(this)[MainViewModel::class.java].seedDemoWhenReady = true
        }
        // adb shell am start -n com.dsai.sigver/.MainActivity --ez selftest true -> demo-scenario self-test (logcat tag SigSelfTest)
        if (intent?.getBooleanExtra("selftest", false) == true) {
            androidx.lifecycle.ViewModelProvider(this)[MainViewModel::class.java].runSelfTestWhenReady = true
        }
        setContent { AppRoot() }
    }
}

class MainViewModel(app: Application) : AndroidViewModel(app) {
    var engine by mutableStateOf<SignatureEngine?>(null); private set
    var initError by mutableStateOf<String?>(null); private set
    var clients by mutableStateOf<List<Client>>(emptyList()); private set
    var events by mutableStateOf<List<Event>>(emptyList()); private set
    @Volatile var runParityWhenReady = false
    @Volatile var runSelfTestWhenReady = false
    @Volatile var seedDemoWhenReady = false

    init {
        viewModelScope.launch(Dispatchers.Default) {
            try {
                check(OpenCVLoader.initLocal()) { "OpenCV failed to load" }
                val e = SignatureEngine(app)
                val ev = e.events()
                withContext(Dispatchers.Main) { engine = e; clients = e.clients; events = ev }
                if (runParityWhenReady) {
                    val dir = e.runParity()
                    android.util.Log.i("SigParity", "parity done: $dir")
                }
                if (seedDemoWhenReady) {
                    e.seedDemo()
                    val ev = e.events()
                    withContext(Dispatchers.Main) { clients = e.clients; events = ev }
                }
                if (runSelfTestWhenReady) {
                    val report = e.selfTest()
                    report.lines().forEach { android.util.Log.i("SigSelfTest", it) }
                    android.util.Log.i("SigSelfTest", "selftest done")
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) { initError = t.message ?: t.toString() }
            }
        }
    }

    fun refresh() { engine?.let { clients = it.clients; events = it.events() } }

    fun clearEvents() { engine?.clearEvents(); refresh() }

    /** Photo file -> bitmap (EXIF rotation applied, at most 2048 px), on a background thread. */
    suspend fun loadBitmap(uri: Uri): Result<android.graphics.Bitmap> = withContext(Dispatchers.Default) {
        val e = engine ?: return@withContext Result.failure(IllegalStateException("model still loading"))
        runCatching { e.loadBitmap(uri) }
    }

    /** Suggested crop box around the signature (left, top, right, bottom) or null. */
    suspend fun suggestBox(bmp: android.graphics.Bitmap): IntArray? = withContext(Dispatchers.Default) {
        if (engine == null) null else runCatching { com.dsai.sigver.ml.Preprocessor.suggestBox(bmp) }.getOrNull()
    }

    /** Cropped photo -> Capture, on a background thread. Errors become user-readable messages. */
    suspend fun capture(bmp: android.graphics.Bitmap): Result<Capture> = withContext(Dispatchers.Default) {
        val e = engine ?: return@withContext Result.failure(IllegalStateException("model still loading"))
        try {
            Result.success(e.capture(bmp))
        } catch (x: NoInkException) {
            Result.failure(IllegalArgumentException("No signature found in the photo. Try again with the signature clearly visible."))
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    suspend fun <T> work(block: (SignatureEngine) -> T): T = withContext(Dispatchers.Default) { block(engine!!) }
}
