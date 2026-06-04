package com.local.phototaggermnn

import androidx.appcompat.app.AppCompatActivity
import android.os.Bundle
import com.local.phototaggermnn.databinding.ActivityMainBinding
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val configPath = File(filesDir, "mnn_models/qwen3-vl-2b/config.json").absolutePath
        binding.sampleText.text = buildString {
            appendLine(nativeRuntimeInfo())
            appendLine()
            append(nativeCheckModel(configPath))
        }
    }

    /**
     * A native method that is implemented by the 'phototaggermnn' native library,
     * which is packaged with this application.
     */
    external fun stringFromJNI(): String
    external fun nativeRuntimeInfo(): String
    external fun nativeCheckModel(configPath: String): String

    companion object {
        init {
            System.loadLibrary("MNN")
            System.loadLibrary("phototaggermnn")
        }
    }
}
