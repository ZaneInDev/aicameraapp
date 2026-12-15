import java.io.File

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val rustDir = rootProject.file("app/src/main/rust")
val rustJniOutDir = layout.buildDirectory.dir("rustJniLibs").get().asFile

android {
    namespace = "com.example.aicam"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.aicam"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    androidResources {
        noCompress += listOf("onnx", "ort", "bin", "param")
    }

    sourceSets {
        getByName("main") {
            jniLibs.directories.add(rustJniOutDir.absolutePath)
        }
    }
}

val buildRustLibs by tasks.registering(Exec::class) {
    workingDir = rustDir
    val isRelease = gradle.startParameter.taskNames.any { it.contains("Release", ignoreCase = true) }
    val profileDir = if (isRelease) "release" else "debug"
    val ndkRoot = System.getenv("ANDROID_NDK_HOME")
        ?: System.getenv("ANDROID_NDK_ROOT")
        ?: System.getenv("ANDROID_HOME")?.let { "$it/ndk" }
        ?: "/usr/local/lib/android/sdk/ndk"

    val hostTag = when {
        System.getProperty("os.name").contains("Mac", ignoreCase = true) -> "darwin-x86_64"
        System.getProperty("os.arch").contains("aarch64", ignoreCase = true) -> "linux-aarch64"
        else -> "linux-x86_64"
    }

    val resolvedNdk = File(ndkRoot).let { root ->
        if (File(root, "toolchains/llvm/prebuilt").exists()) {
            root
        } else {
            root.listFiles()?.filter { it.isDirectory }?.sortedDescending()?.firstOrNull() ?: root
        }
    }

    val llvmBin = File(resolvedNdk, "toolchains/llvm/prebuilt/$hostTag/bin")
    val existingPath = System.getenv("PATH") ?: ""
    environment("PATH", "${llvmBin.absolutePath}:$existingPath")
    environment("ANDROID_NDK_HOME", resolvedNdk.absolutePath)

    val cargoArgs = mutableListOf("build", "--target", "aarch64-linux-android")
    if (isRelease) {
        cargoArgs += "--release"
    }

    commandLine = listOf("cargo") + cargoArgs

    doLast {
        val builtSo = File(rustDir, "target/aarch64-linux-android/$profileDir/libaicam.so")
        val outAbiDir = File(rustJniOutDir, "arm64-v8a")
        outAbiDir.mkdirs()
        builtSo.copyTo(File(outAbiDir, "libaicam.so"), overwrite = true)
        val ndkCandidates = listOfNotNull(
            System.getenv("ANDROID_NDK_HOME"),
            System.getenv("ANDROID_NDK_ROOT"),
            System.getenv("ANDROID_NDK")
        ).map { File(it) } + (
            listOfNotNull(System.getenv("ANDROID_SDK_ROOT"), System.getenv("ANDROID_HOME"))
                .map { File(it, "ndk") }
                .flatMap { ndkRoot -> ndkRoot.listFiles()?.toList() ?: emptyList() }
        )
        val libCpp = ndkCandidates
            .map { File(it, "toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so") }
            .firstOrNull { it.exists() }
        if (libCpp != null) {
            libCpp.copyTo(File(outAbiDir, "libc++_shared.so"), overwrite = true)
        }
        val targetDir = File(rustDir, "target/aarch64-linux-android/$profileDir")
        targetDir.walkTopDown().filter { it.isFile && it.name.startsWith("libonnxruntime") && it.name.endsWith(".so") }.forEach { soFile ->
            soFile.copyTo(File(outAbiDir, soFile.name), overwrite = true)
        }
    }
}

tasks.configureEach {
    if (name.startsWith("merge") && name.endsWith("JniLibFolders")) {
        dependsOn(buildRustLibs)
    }
}

dependencies {
    val cameraxVersion = "1.5.3"
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")
}
