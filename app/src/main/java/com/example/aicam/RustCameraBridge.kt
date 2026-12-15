package com.example.aicam

object RustCameraBridge {
    init {
        System.loadLibrary("aicam")
    }

    external fun initModel(onnxBytes: ByteArray?): Boolean

    external fun upscaleAndEncodePng(
        rgbaBytes: ByteArray,
        width: Int,
        height: Int,
        scaleFactor: Int,
        tileSize: Int,
        tileOverlap: Int
    ): ByteArray?
}
