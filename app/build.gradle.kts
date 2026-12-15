plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val rustDir = rootProject.file("rust")
val rustJniOutDir = layout.buildDirectory.dir("rustJniLibs").get().asFile
val debugAbis = (project.findProperty("rust.debugAbis") as String? ?: "arm64-v8a")
    .split(",")
    .map { it.trim() }
    .filter { it.isNotEmpty() }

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
    val abis = if (isRelease) listOf("arm64-v8a") else debugAbis
    val argsList = mutableListOf("ndk", "--platform", "26")
    abis.forEach { abi ->
        argsList += listOf("-t", abi)
    }
    argsList += listOf("-o", rustJniOutDir.absolutePath, "build")
    if (isRelease) {
        argsList += "--release"
    }
    commandLine = listOf("cargo") + argsList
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
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")

    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")
}
