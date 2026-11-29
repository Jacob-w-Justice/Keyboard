import java.net.URI
import java.security.MessageDigest

plugins {
    alias(libs.plugins.android.application)
}

val modelAssetsDir = layout.projectDirectory.dir("asr4all-medium")
val prepareAsr4AllMediumModel = tasks.register("prepareAsr4AllMediumModel") {
    notCompatibleWithConfigurationCache("Downloads the locally ignored ASR4ALL model bundle")
    outputs.dir(modelAssetsDir)
    doLast {
        val directory = modelAssetsDir.asFile
        directory.mkdirs()
        val revision = "7d6e9145109a5bece4f05831d046e93d27e38a99"
        val files = mapOf(
            "asr_encoder.pte" to "executorch/xnnpack_int8/asr_encoder.pte",
            "metadata.json" to "executorch/xnnpack_int8/metadata.json",
            "ops.txt" to "executorch/xnnpack_int8/ops.txt",
            "LICENSE" to "LICENSE"
        )
        files.forEach { (name, repositoryPath) ->
            val destination = directory.resolve(name)
            if (!destination.isFile || destination.length() == 0L) {
                val temporary = directory.resolve("$name.part")
                val connection = URI.create(
                    "https://huggingface.co/futo-org/asr4all-m/resolve/$revision/$repositoryPath"
                ).toURL().openConnection()
                connection.connectTimeout = 30_000
                connection.readTimeout = 180_000
                connection.getInputStream().use { input ->
                    temporary.outputStream().buffered().use { output -> input.copyTo(output) }
                }
                if (name == "asr_encoder.pte") {
                    val digest = MessageDigest.getInstance("SHA-256")
                        .digest(temporary.readBytes())
                        .joinToString("") { "%02x".format(it) }
                    check(digest == "d08648b914a90669986f943011099fb518783ca0bebb3fd9a4ded53ad5067763") {
                        "The downloaded ASR4ALL Medium model failed SHA-256 verification."
                    }
                }
                check(temporary.renameTo(destination)) { "Unable to install $name" }
            }
        }
    }
}

android {
    namespace = "key.board"
    sourceSets.getByName("main").assets.srcDir(modelAssetsDir)
    androidResources {
        noCompress += "pte"
    }
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "key.board"
        minSdk = 36
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

tasks.named("preBuild") {
    dependsOn(prepareAsr4AllMediumModel)
}

dependencies {
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    implementation("org.pytorch:executorch-android:1.5.1")
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}