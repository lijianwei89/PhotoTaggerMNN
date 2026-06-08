package com.local.phototaggermnn

import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.appcompat.app.AppCompatActivity
import android.os.Bundle
import android.util.Log
import androidx.activity.result.contract.ActivityResultContracts
import com.local.phototaggermnn.databinding.ActivityMainBinding
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var selectedBitmap: Bitmap? = null
    private var selectedImageUri: Uri? = null
    private val timeFormat = SimpleDateFormat("HH:mm:ss", Locale.US)

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri == null) {
            appendLog("Image picker cancelled")
            return@registerForActivityResult
        }
        selectedImageUri = uri
        appendLog("Selected image uri=$uri")
        runCatching {
            val source = ImageDecoder.createSource(contentResolver, uri)
            val decoded = ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }.copy(Bitmap.Config.ARGB_8888, false)
            selectedBitmap = downscaleForDebug(decoded)
            binding.imagePreview.setImageBitmap(selectedBitmap)
            binding.imageStatusText.text = "Image: ${selectedBitmap?.width}x${selectedBitmap?.height}"
            appendLog("Image decoded ${selectedBitmap?.width}x${selectedBitmap?.height}")
        }.onFailure {
            selectedBitmap = null
            binding.imageStatusText.text = "Image decode failed"
            appendLog("Image decode failed: ${it.message}", isError = true)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.promptEdit.setText("请描述这张图片，并给出适合的中文标签。")
        binding.runtimeText.text = buildString {
            appendLine(nativeRuntimeInfo())
            appendLine()
            append(nativeCheckModel(modelConfigPath()))
        }

        binding.pickImageButton.setOnClickListener {
            appendLog("Opening image picker")
            pickImage.launch("image/*")
        }
        binding.loadModelButton.setOnClickListener {
            loadModelInBackground()
        }
        binding.generateButton.setOnClickListener {
            generateInBackground()
        }

        appendLog("App started")
    }

    override fun onDestroy() {
        nativeReleaseModel()
        super.onDestroy()
    }

    private fun modelConfigPath(): String =
        File(filesDir, "mnn_models/qwen3-vl-2b/config.json").absolutePath

    private fun loadModelInBackground() {
        setBusy(true)
        binding.outputText.text = "Loading model..."
        appendLog("Load model requested")
        Thread {
            val started = System.currentTimeMillis()
            val result = runCatching {
                nativeLoadModel(modelConfigPath(), File(cacheDir, "mnn").absolutePath)
            }.getOrElse {
                "Load model failed: ${it.message}"
            }
            runOnUiThread {
                binding.outputText.text = result
                appendLog("Load model finished in ${System.currentTimeMillis() - started} ms: $result")
                setBusy(false)
            }
        }.start()
    }

    private fun generateInBackground() {
        val prompt = binding.promptEdit.text?.toString()?.trim().orEmpty()
        if (prompt.isEmpty()) {
            appendLog("Prompt is empty", isError = true)
            return
        }
        setBusy(true)
        binding.outputText.text = "Generating..."
        val maxTokens = binding.maxTokensEdit.text?.toString()?.toIntOrNull()?.coerceIn(16, 2048) ?: 512
        appendLog("Generate requested. hasImage=${selectedBitmap != null}, promptLength=${prompt.length}, maxTokens=$maxTokens")
        val bitmap = selectedBitmap
        Thread {
            val started = System.currentTimeMillis()
            val result = runCatching {
                nativeGenerate(prompt, bitmap, maxTokens)
            }.getOrElse {
                "Generate failed: ${it.message}"
            }
            runOnUiThread {
                binding.outputText.text = result
                appendLog("Generate finished in ${System.currentTimeMillis() - started} ms, outputLength=${result.length}")
                setBusy(false)
            }
        }.start()
    }

    private fun downscaleForDebug(bitmap: Bitmap): Bitmap {
        val maxSide = 1024
        val side = max(bitmap.width, bitmap.height)
        if (side <= maxSide) {
            return bitmap
        }
        val scale = maxSide.toFloat() / side
        val width = (bitmap.width * scale).toInt().coerceAtLeast(1)
        val height = (bitmap.height * scale).toInt().coerceAtLeast(1)
        appendLog("Downscaling image ${bitmap.width}x${bitmap.height} -> ${width}x${height}")
        return Bitmap.createScaledBitmap(bitmap, width, height, true)
    }

    private fun setBusy(busy: Boolean) {
        binding.pickImageButton.isEnabled = !busy
        binding.loadModelButton.isEnabled = !busy
        binding.generateButton.isEnabled = !busy
    }

    private fun appendLog(message: String, isError: Boolean = false) {
        val line = "${timeFormat.format(Date())} $message"
        if (isError) {
            Log.e(TAG, message)
        } else {
            Log.i(TAG, message)
        }
        binding.logText.append(line)
        binding.logText.append("\n")
    }

    external fun stringFromJNI(): String
    external fun nativeRuntimeInfo(): String
    external fun nativeCheckModel(configPath: String): String
    external fun nativeLoadModel(configPath: String, cachePath: String): String
    external fun nativeGenerate(prompt: String, bitmap: Bitmap?, maxNewTokens: Int): String
    external fun nativeReleaseModel()

    companion object {
        private const val TAG = "PhotoTaggerMNN"

        init {
            System.loadLibrary("MNN")
            System.loadLibrary("phototaggermnn")
        }
    }
}
