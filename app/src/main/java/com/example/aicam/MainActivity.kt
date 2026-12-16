package com.example.aicam

import android.Manifest
import android.content.ContentValues
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.example.aicam.databinding.ActivityMainBinding
import java.io.ByteArrayOutputStream
import java.io.FileNotFoundException
import java.io.IOException
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private var imageCapture: ImageCapture? = null

    companion object {
        private const val TAG = "AiCam"
        private const val ONNX_ASSET_PATH = "models/realesr-general-x4v3.onnx"
        private const val SCALE_FACTOR = 4
        private const val TILE_SIZE = 128
        private const val TILE_OVERLAP = 16
    }

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            Log.d(TAG, "STEP 5: before startCamera")
            startCamera()
        } else {
            Toast.makeText(this, "Camera permission is required", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()

        Log.d(TAG, "STEP 1: before initModel")
        cameraExecutor.execute {
            Log.d(TAG, "STEP 2: inside cameraExecutor before tryLoadAssetBytes")
            val onnxBytes = tryLoadAssetBytes(ONNX_ASSET_PATH)
            Log.d(TAG, "STEP 3: onnxBytes size=${onnxBytes?.size ?: -1}")
            val modelLoaded = RustCameraBridge.initModel(onnxBytes)
            Log.i(TAG, "STEP 4: Rust ONNX model loaded: $modelLoaded (asset=$ONNX_ASSET_PATH)")
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        binding.captureButton.setOnClickListener {
            takeAndSavePng()
        }
    }

    private fun tryLoadAssetBytes(assetPath: String): ByteArray? {
        return try {
            assets.open(assetPath).use { it.readBytes() }
        } catch (_: FileNotFoundException) {
            Log.w(TAG, "ONNX asset not found at $assetPath; using fallback upscaler.")
            null
        } catch (ioe: IOException) {
            Log.e(TAG, "Error reading asset $assetPath", ioe)
            null
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    imageCapture
                )
            } catch (ex: Exception) {
                Log.e(TAG, "Failed to bind camera use cases", ex)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun takeAndSavePng() {
        val capture = imageCapture ?: return
        binding.captureButton.isEnabled = false
        binding.statusText.text = getString(R.string.status_processing)

        capture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    try {
                        val rgba = imageProxyToRgba(image)
                        val pngBytes = RustCameraBridge.upscaleAndEncodePng(
                            rgbaBytes = rgba,
                            width = image.width,
                            height = image.height,
                            scaleFactor = SCALE_FACTOR,
                            tileSize = TILE_SIZE,
                            tileOverlap = TILE_OVERLAP
                        )

                        if (pngBytes != null) {
                            writePngToGallery(pngBytes)
                            runOnUiThread {
                                Toast.makeText(
                                    this@MainActivity,
                                    "Saved PNG (${pngBytes.size / 1024} KB)",
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        } else {
                            runOnUiThread {
                                Toast.makeText(
                                    this@MainActivity,
                                    "Failed to process image in Rust",
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        }
                    } finally {
                        image.close()
                        runOnUiThread {
                            binding.captureButton.isEnabled = true
                            binding.statusText.text = getString(R.string.status_ready)
                        }
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    Log.e(TAG, "Capture error", exception)
                    runOnUiThread {
                        binding.captureButton.isEnabled = true
                        binding.statusText.text = getString(R.string.status_ready)
                        Toast.makeText(
                            this@MainActivity,
                            "Capture failed: ${exception.message}",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }
            }
        )
    }

    private fun imageProxyToRgba(image: ImageProxy): ByteArray {
        val bmp: Bitmap = if (image.format == ImageFormat.JPEG || image.planes.size == 1) {
            val jpegBuffer: ByteBuffer = image.planes[0].buffer
            val jpegBytes = ByteArray(jpegBuffer.remaining())
            jpegBuffer.get(jpegBytes)
            BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)
                ?: throw IllegalStateException("Failed to decode JPEG ImageProxy")
        } else {
            require(image.planes.size >= 3) { "Expected 3 planes for YUV image, got ${image.planes.size}" }
            val yBuffer: ByteBuffer = image.planes[0].buffer
            val uBuffer: ByteBuffer = image.planes[1].buffer
            val vBuffer: ByteBuffer = image.planes[2].buffer

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)
            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize)
            uBuffer.get(nv21, ySize + vSize, uSize)

            val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
            val jpegStream = ByteArrayOutputStream()
            yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 100, jpegStream)
            BitmapFactory.decodeByteArray(jpegStream.toByteArray(), 0, jpegStream.size())
                ?: throw IllegalStateException("Failed to decode compressed YUV JPEG")
        }

        val argb = IntArray(bmp.width * bmp.height)
        bmp.getPixels(argb, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        bmp.recycle()

        val rgba = ByteArray(argb.size * 4)
        for (i in argb.indices) {
            val px = argb[i]
            val idx = i * 4
            rgba[idx] = ((px ushr 16) and 0xFF).toByte()
            rgba[idx + 1] = ((px ushr 8) and 0xFF).toByte()
            rgba[idx + 2] = (px and 0xFF).toByte()
            rgba[idx + 3] = ((px ushr 24) and 0xFF).toByte()
        }
        return rgba
    }

    private fun writePngToGallery(pngBytes: ByteArray) {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "aicam_${System.currentTimeMillis()}.png")
            put(MediaStore.MediaColumns.MIME_TYPE, "image/png")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.MediaColumns.RELATIVE_PATH, "Pictures/AiCamera")
            }
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: return
        contentResolver.openOutputStream(uri)?.use { out ->
            out.write(pngBytes)
            out.flush()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }
}
