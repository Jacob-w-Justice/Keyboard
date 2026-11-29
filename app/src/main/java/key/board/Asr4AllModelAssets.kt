package key.board

import android.content.Context
import java.io.File

internal object Asr4AllModelAssets {
    private const val ASSET_DIRECTORY = "asr4all-medium"
    private val REQUIRED_FILES = listOf("asr_encoder.pte", "metadata.json")

    data class PackagedModel(
        val modelFile: File,
        val metadataFile: File
    )

    fun installFromAssets(context: Context): PackagedModel {
        val destination = File(context.filesDir, ASSET_DIRECTORY)
        check(destination.exists() || destination.mkdirs()) {
            "Unable to create the private ASR4ALL model directory."
        }
        REQUIRED_FILES.forEach { name ->
            // Gradle adds the model directory itself as an asset source, so its files are at the asset root.
            val assetPath = name
            val assetLength = context.assets.open(assetPath).use { it.available().toLong() }
            val outputFile = File(destination, name)
            if (!outputFile.isFile || outputFile.length() != assetLength) {
                val temporary = File(destination, "$name.part")
                context.assets.open(assetPath).use { input ->
                    temporary.outputStream().buffered().use { output -> input.copyTo(output) }
                }
                if (!temporary.renameTo(outputFile)) {
                    temporary.copyTo(outputFile, overwrite = true)
                    temporary.delete()
                }
            }
        }
        return PackagedModel(
            modelFile = File(destination, "asr_encoder.pte"),
            metadataFile = File(destination, "metadata.json")
        )
    }
}
