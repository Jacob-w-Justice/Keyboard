package key.board

import android.content.Context
import android.os.SystemClock
import android.util.Log
import org.json.JSONObject
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module as ExecuTorchModule
import org.pytorch.executorch.Tensor

/**
 * Kotlin streaming wrapper for the pinned ASR4ALL Medium XNNPACK INT8 PTE.
 *
 * Tensor contracts are pinned to the model revision that is fetched by app/build.gradle.kts.
 * ExecuTorch's Android MethodMetadata exposes names/backends but not tensor shape or dtype,
 * so these dimensions are recorded from the PTE's own MethodMetadata during development.
 */
internal class Asr4AllMediumEngine private constructor(
    private val module: ExecuTorchModule,
    metadata: JSONObject,
    private val tier: Tier,
    private val pcecEnabled: Boolean
) : AutoCloseable {

    data class Transcript(
        val raw: String,
        val processed: String?
    )

    private data class Tier(
        val method: String,
        val pcmSamples: Int,
        val commitFrames: Int,
        val lookaheadFrames: Int,
        val pcecMethod: String,
        val pcecFlushMethod: String
    )

    companion object {
        private const val SAMPLES_PER_FRAME = 640
        private const val HIDDEN_SIZE = 512
        private const val LOGIT_VOCAB_SIZE = 257
        private const val FILTER_CACHE_SIZE = 1_728_000
        private const val ATTENTION_CACHE_SIZE = 548_354
        private const val PCEC_CACHE_SIZE = 166_976
        private val PAUSE_THRESHOLDS = intArrayOf(1, 2, 4, 8, 16, 32, 64, 128)

        private val KNOWN_TIERS = mapOf(
            "stream_c16r4" to Pair(24_960, 16),
            "stream_c32r8" to Pair(48_000, 32),
            "stream_c64r16" to Pair(94_080, 64),
            "stream_c128r24" to Pair(160_640, 128),
            "stream_c256r32" to Pair(268_160, 256),
            "stream_c512r8" to Pair(355_200, 512)
        )

        fun load(context: Context, pcecEnabled: Boolean, vadEnabled: Boolean): Asr4AllMediumEngine {
            val files = Asr4AllModelAssets.installFromAssets(context)
            val metadata = JSONObject(files.metadataFile.readText())
            val module = ExecuTorchModule.load(files.modelFile.absolutePath)
            try {
                val declaredMethods = module.getMethods().toSet()
                val requiredMethods = buildSet {
                    add("stream_c16r4")
                    if (pcecEnabled) {
                        add("pcec_c16")
                        add("pcec_c16_flush")
                    }
                    if (vadEnabled) add("vad_dft")
                }
                check(declaredMethods.containsAll(requiredMethods)) {
                    "The bundled ExecuTorch program is missing a required ASR4ALL method."
                }
                val defaultName = metadata.getString("default_tier")
                val tierObject = metadata.getJSONArray("tiers")
                    .let { list ->
                        (0 until list.length())
                            .map(list::getJSONObject)
                            .firstOrNull { it.getString("name") == defaultName }
                    } ?: error("ASR4ALL metadata does not declare its default tier.")
                val dimensions = KNOWN_TIERS[defaultName]
                    ?: error("Unsupported bundled ASR4ALL tier: $defaultName")
                val geometry = metadata.getJSONObject("provenance")
                    .getJSONObject("tier_geometry")
                    .getJSONObject(defaultName)
                val pcec = tierObject.getJSONObject("pcec")
                val tier = Tier(
                    method = defaultName,
                    pcmSamples = dimensions.first,
                    commitFrames = geometry.getInt("commit_frames"),
                    lookaheadFrames = geometry.getInt("receptive_lookahead_frames"),
                    pcecMethod = pcec.getString("name"),
                    pcecFlushMethod = pcec.getString("flush")
                )
                check(declaredMethods.contains(tier.method)) {
                    "The bundled ASR4ALL stream method was not found: ${tier.method}"
                }
                if (pcecEnabled) {
                    check(declaredMethods.contains(tier.pcecMethod) &&
                        declaredMethods.contains(tier.pcecFlushMethod)
                    ) {
                        "The bundled ASR4ALL PCEC methods are missing."
                    }
                }
                module.loadMethod(tier.method)
                if (vadEnabled) module.loadMethod("vad_dft")
                return Asr4AllMediumEngine(module, metadata, tier, pcecEnabled)
            } catch (error: Throwable) {
                module.close()
                throw error
            }
        }
    }

    private val vocabulary = metadata.getJSONArray("vocab").toStringArray()
    private val blankId = metadata.getInt("blank_id")
    private val pcecMeta = metadata.getJSONObject("pcec")
    private val pcecVocabulary = pcecMeta.getJSONArray("vocab").toStringArray()
    private val pcecBlankId = pcecMeta.getInt("blank_id")
    private val pcecControl = pcecMeta.getJSONObject("ctrl")
    private val session = StreamingSession(
        module, tier, vocabulary, blankId, pcecMeta, pcecVocabulary, pcecBlankId, pcecControl, pcecEnabled
    )

    fun accept(pcm16kMono: FloatArray, onRawAvailable: (String) -> Unit): Transcript {
        session.accept(pcm16kMono, onRawAvailable)
        return Transcript(session.rawTranscript(), session.processedTranscript(includeTail = false))
    }

    fun detectSpeech(oneSecondOfPcm16kMono: FloatArray): FloatArray {
        require(oneSecondOfPcm16kMono.size == 16_000) { "VAD expects exactly one second of 16 kHz mono PCM." }
        val outputs = module.execute(
            "vad_dft",
            EValue.from(Tensor.fromBlob(oneSecondOfPcm16kMono, longArrayOf(1, 16_000)))
        )
        check(outputs.isNotEmpty()) { "ASR4ALL VAD returned no speech scores." }
        return outputs[0].toTensor().dataAsFloatArray
    }

    fun finish(onRawAvailable: (String) -> Unit): Transcript {
        session.finish(onRawAvailable)
        return Transcript(session.rawTranscript(), session.processedTranscript(includeTail = true))
    }

    override fun close() {
        module.close()
    }

    private class StreamingSession(
        private val module: ExecuTorchModule,
        private val tier: Tier,
        private val vocabulary: Array<String>,
        private val blankId: Int,
        pcecMeta: JSONObject,
        pcecVocabulary: Array<String>,
        pcecBlankId: Int,
        pcecControl: JSONObject,
        pcecEnabled: Boolean
    ) {
        private val pcmBuffer = FloatArrayBuffer()
        private val frameIds = ArrayList<Int>()
        private var filterCache = FloatArray(FILTER_CACHE_SIZE)
        private var attentionCache = FloatArray(ATTENTION_CACHE_SIZE)
        private var pcec: PcecSession? = if (pcecEnabled) PcecSession(
            module = module,
            metadata = pcecMeta,
            vocabulary = pcecVocabulary,
            blankId = pcecBlankId,
            control = pcecControl,
            method = tier.pcecMethod,
            flushMethod = tier.pcecFlushMethod,
            commit = if (tier.commitFrames <= 32) 16 else 64
        ) else null
        private var finished = false
        private var decodeSequence = 0
        private var previousDecodeNs = 0L

        fun accept(samples: FloatArray, onRawAvailable: (String) -> Unit) {
            check(!finished) { "This ASR4ALL session is already finished." }
            pcmBuffer.append(samples)
            while (pcmBuffer.size >= tier.pcmSamples) {
                runEncoderStep(onRawAvailable)
                pcmBuffer.remove(SAMPLES_PER_FRAME * tier.commitFrames)
            }
        }

        fun finish(onRawAvailable: (String) -> Unit) {
            if (finished) return
            while (pcmBuffer.size > 0) {
                runEncoderStep(onRawAvailable)
                pcmBuffer.remove(SAMPLES_PER_FRAME * tier.commitFrames)
            }
            pcec?.finish()
            finished = true
        }

        fun rawTranscript(): String = decodeAsrRaw(frameIds, vocabulary, blankId)

        fun processedTranscript(includeTail: Boolean): String? =
            pcec?.render(includeTail)?.takeIf(String::isNotBlank)

        private fun runEncoderStep(onRawAvailable: (String) -> Unit) {
            val encoderStartedNs = SystemClock.elapsedRealtimeNanos()
            val pendingAudioMs = pcmBuffer.size * 1000L / 16_000L
            val window = FloatArray(tier.pcmSamples)
            pcmBuffer.copyInto(window, minOf(pcmBuffer.size, window.size))
            val outputs = module.execute(
                tier.method,
                EValue.from(Tensor.fromBlob(window, longArrayOf(1, window.size.toLong()))),
                EValue.from(Tensor.fromBlob(filterCache, longArrayOf(FILTER_CACHE_SIZE.toLong()))),
                EValue.from(Tensor.fromBlob(attentionCache, longArrayOf(ATTENTION_CACHE_SIZE.toLong())))
            )
            check(outputs.size == 4) {
                "ASR4ALL stream method returned ${outputs.size} outputs; expected logits, two caches, and hidden states."
            }

            val inferenceFinishedNs = SystemClock.elapsedRealtimeNanos()
            val logits = outputs[0].toTensor().dataAsFloatArray
            filterCache = outputs[1].toTensor().dataAsFloatArray
            attentionCache = outputs[2].toTensor().dataAsFloatArray
            val hidden = outputs[3].toTensor().dataAsFloatArray
            val currentIds = IntArray(tier.commitFrames)
            for (frame in 0 until tier.commitFrames) {
                val base = frame * LOGIT_VOCAB_SIZE
                var bestToken = 0
                var bestScore = Float.NEGATIVE_INFINITY
                for (token in 0 until LOGIT_VOCAB_SIZE) {
                    val score = logits[base + token]
                    if (score > bestScore) {
                        bestScore = score
                        bestToken = token
                    }
                }
                currentIds[frame] = bestToken
            }
            currentIds.forEach(frameIds::add)
            val decodeStartedNs = SystemClock.elapsedRealtimeNanos()
            val raw = decodeAsrRaw(frameIds, vocabulary, blankId)
            val decodedNs = SystemClock.elapsedRealtimeNanos()
            decodeSequence++
            val intervalMs = if (previousDecodeNs == 0L) -1L else
                (decodedNs - previousDecodeNs) / 1_000_000L
            previousDecodeNs = decodedNs
            Log.d(
                "VoiceASRLatency",
                "event=decode sequence=$decodeSequence window_audio_ms=${window.size * 1000L / 16_000L} " +
                    "pending_audio_ms=$pendingAudioMs commit_audio_ms=${tier.commitFrames * 40L} " +
                    "encoder_ms=${(inferenceFinishedNs - encoderStartedNs) / 1_000_000L} " +
                    "decoder_ms=${(decodedNs - decodeStartedNs) / 1_000_000L} " +
                    "publish_interval_ms=$intervalMs chars=${raw.length}"
            )
            onRawAvailable(raw)
            pcec?.accept(currentIds, hidden, currentIds.size, blankId)
        }
    }

    private class PcecSession(
        private val module: ExecuTorchModule,
        private val metadata: JSONObject,
        private val vocabulary: Array<String>,
        private val blankId: Int,
        private val control: JSONObject,
        private val method: String,
        private val flushMethod: String,
        private val commit: Int
    ) {
        private data class OpenToken(
            val id: Int,
            val hiddenSum: DoubleArray,
            var frameCount: Int,
            val leadingBlanks: Int
        )

        private val lookahead = when (commit) {
            16 -> 16
            64 -> 16
            else -> error("Unsupported ASR4ALL PCEC commit size: $commit")
        }
        private val ids = ArrayList<Int>()
        private val pauses = ArrayList<Int>()
        private val acoustic = ArrayList<FloatArray>()
        private val slots = ArrayList<Int>()
        private var filterCache = FloatArray(PCEC_CACHE_SIZE)
        private var seenCache = longArrayOf(0L)
        private var openToken: OpenToken? = null
        private var blankRun = 0
        private var previousFrameId = -1
        private var consumedTokens = 0
        private var finished = false

        fun accept(frameIds: IntArray, hidden: FloatArray, validFrames: Int, encoderBlank: Int) {
            for (frame in 0 until validFrames) {
                val token = frameIds[frame]
                if (token != previousFrameId && token != encoderBlank) {
                    openToken?.let(::emitOpenToken)
                    openToken = OpenToken(
                        id = token,
                        hiddenSum = DoubleArray(HIDDEN_SIZE) { hidden[frame * HIDDEN_SIZE + it].toDouble() },
                        frameCount = 1,
                        leadingBlanks = blankRun
                    )
                    blankRun = 0
                } else if (openToken != null) {
                    val current = openToken!!
                    for (i in 0 until HIDDEN_SIZE) {
                        current.hiddenSum[i] += hidden[frame * HIDDEN_SIZE + i]
                    }
                    current.frameCount++
                }
                previousFrameId = token
                if (token == encoderBlank) blankRun++
            }
            drain()
        }

        fun finish() {
            if (finished) return
            openToken?.let(::emitOpenToken)
            openToken = null
            drain()
            finished = true
        }

        fun render(includeTail: Boolean): String {
            val visibleSlots = ArrayList<Int>(slots.size + if (includeTail) commit * 2 else 0)
            visibleSlots.addAll(slots)
            if (includeTail) visibleSlots.addAll(readTailSlots())
            return renderPcecSlots(metadata, vocabulary, blankId, control, visibleSlots)
        }

        private fun emitOpenToken(token: OpenToken) {
            ids += token.id
            val pooled = FloatArray(HIDDEN_SIZE) { index ->
                (token.hiddenSum[index] / token.frameCount).toFloat()
            }
            acoustic += pooled
            pauses += PAUSE_THRESHOLDS.count { token.leadingBlanks >= it }
        }

        private fun drain() {
            while (ids.size >= commit) {
                val inputIds = LongArray(commit) { i ->
                    if (i < ids.size) ids[i].toLong() else metadata.getInt("pad_in").toLong()
                }
                val inputPauses = LongArray(commit) { i ->
                    if (i < pauses.size && metadata.optBoolean("real_pause", false)) {
                        pauses[i].toLong()
                    } else {
                        metadata.getInt("pause_blackout").toLong()
                    }
                }
                val inputAcoustic = FloatArray(commit * HIDDEN_SIZE)
                for (i in 0 until minOf(commit, acoustic.size)) {
                    System.arraycopy(acoustic[i], 0, inputAcoustic, i * HIDDEN_SIZE, HIDDEN_SIZE)
                }
                val keep = FloatArray(commit)
                val outputs = module.execute(
                    method,
                    EValue.from(Tensor.fromBlob(inputIds, longArrayOf(1, commit.toLong()))),
                    EValue.from(Tensor.fromBlob(inputPauses, longArrayOf(1, commit.toLong()))),
                    EValue.from(Tensor.fromBlob(inputAcoustic, longArrayOf(1, commit.toLong(), HIDDEN_SIZE.toLong()))),
                    EValue.from(Tensor.fromBlob(keep, longArrayOf(1, commit.toLong()))),
                    EValue.from(Tensor.fromBlob(filterCache, longArrayOf(1, PCEC_CACHE_SIZE.toLong()))),
                    EValue.from(Tensor.fromBlob(seenCache, longArrayOf(1)))
                )
                check(outputs.size == 3) { "ASR4ALL PCEC returned an unexpected output contract." }
                val resultSlots = outputs[0].toTensor().dataAsLongArray
                val skip = minOf(2 * commit, maxOf(0, 2 * lookahead - 2 * consumedTokens))
                for (i in skip until 2 * commit) slots.add(resultSlots[i].toInt())
                filterCache = outputs[1].toTensor().dataAsFloatArray
                seenCache = outputs[2].toTensor().dataAsLongArray
                repeat(commit) {
                    if (ids.isNotEmpty()) ids.removeAt(0)
                    if (pauses.isNotEmpty()) pauses.removeAt(0)
                    if (acoustic.isNotEmpty()) acoustic.removeAt(0)
                }
                consumedTokens += commit
            }
        }

        private fun readTailSlots(): List<Int> {
            val realCount = ids.size
            val inputIds = LongArray(commit) { i ->
                if (i < realCount) ids[i].toLong() else metadata.getInt("pad_in").toLong()
            }
            val inputPauses = LongArray(commit) { i ->
                if (i < realCount && metadata.optBoolean("real_pause", false)) {
                    pauses[i].toLong()
                } else {
                    metadata.getInt("pause_blackout").toLong()
                }
            }
            val inputAcoustic = FloatArray(commit * HIDDEN_SIZE)
            for (i in 0 until realCount) {
                System.arraycopy(acoustic[i], 0, inputAcoustic, i * HIDDEN_SIZE, HIDDEN_SIZE)
            }
            val keep = FloatArray(commit)
            val outputs = module.execute(
                flushMethod,
                EValue.from(Tensor.fromBlob(inputIds, longArrayOf(1, commit.toLong()))),
                EValue.from(Tensor.fromBlob(inputPauses, longArrayOf(1, commit.toLong()))),
                EValue.from(Tensor.fromBlob(inputAcoustic, longArrayOf(1, commit.toLong(), HIDDEN_SIZE.toLong()))),
                EValue.from(Tensor.fromBlob(keep, longArrayOf(1, commit.toLong()))),
                EValue.from(Tensor.fromBlob(longArrayOf(realCount.toLong()), longArrayOf())),
                EValue.from(Tensor.fromBlob(filterCache, longArrayOf(1, PCEC_CACHE_SIZE.toLong()))),
                EValue.from(Tensor.fromBlob(seenCache, longArrayOf(1)))
            )
            val resultSlots = outputs[0].toTensor().dataAsLongArray
            val valid = 2 * lookahead + 2 * realCount + 1
            val skip = maxOf(0, 2 * lookahead - 2 * consumedTokens)
            return resultSlots.slice(skip until valid).map(Long::toInt)
        }
    }

    private class FloatArrayBuffer {
        private var values = FloatArray(0)
        var size: Int = 0
            private set

        fun append(newValues: FloatArray) {
            if (newValues.isEmpty()) return
            ensureCapacity(size + newValues.size)
            System.arraycopy(newValues, 0, values, size, newValues.size)
            size += newValues.size
        }

        fun copyInto(destination: FloatArray, count: Int) {
            val copyCount = minOf(count, size, destination.size)
            if (copyCount > 0) System.arraycopy(values, 0, destination, 0, copyCount)
        }

        fun remove(count: Int) {
            val actualCount = count.coerceIn(0, size)
            if (actualCount == 0) return
            val remaining = size - actualCount
            if (remaining > 0) System.arraycopy(values, actualCount, values, 0, remaining)
            size = remaining
        }

        private fun ensureCapacity(required: Int) {
            if (required <= values.size) return
            var nextSize = maxOf(4096, values.size)
            while (nextSize < required) nextSize = nextSize * 2
            values = values.copyOf(nextSize)
        }
    }

}

private data class Asr4AllPcecWord(
    val pieces: MutableList<String>,
    val casing: Int,
    var punctuation: String
)

private fun decodeAsrRaw(frameIds: List<Int>, vocabulary: Array<String>, blankId: Int): String {
    val result = StringBuilder()
    var previous = -1
    frameIds.forEach { id ->
        if (id != previous && id != blankId && id in vocabulary.indices) result.append(vocabulary[id])
        previous = id
    }
    return result.toString().trim().replace(Regex("\\s+"), " ")
}

private fun renderPcecSlots(
    metadata: JSONObject,
    vocabulary: Array<String>,
    blankId: Int,
    control: JSONObject,
    slots: List<Int>
): String {
    val capId = control.getInt("cap")
    val allCapsId = control.getInt("allcaps")
    val periodId = control.getInt("period")
    val commaId = control.getInt("comma")
    val questionId = control.getInt("question")
    val words = ArrayList<Asr4AllPcecWord>()
    var pendingCase = 0
    var previous = -1
    slots.forEach { id ->
        if (id == previous || id == blankId) {
            previous = id
            return@forEach
        }
        previous = id
        when (id) {
            capId -> pendingCase = 1
            allCapsId -> pendingCase = 2
            periodId -> if (words.isNotEmpty()) words.last().punctuation = "."
            commaId -> if (words.isNotEmpty()) words.last().punctuation = ","
            questionId -> if (words.isNotEmpty()) words.last().punctuation = "?"
            else -> if (id in vocabulary.indices && vocabulary[id].isNotEmpty()) {
                val piece = vocabulary[id]
                if (piece.startsWith(" ") || words.isEmpty()) {
                    words.add(Asr4AllPcecWord(mutableListOf(piece), pendingCase, ""))
                    pendingCase = 0
                } else {
                    words.last().pieces.add(piece)
                }
            }
        }
    }
    var sentenceStart = true
    return words.mapNotNull { word ->
        var text = word.pieces.joinToString("").trim()
        if (text.isEmpty()) return@mapNotNull null
        when {
            word.casing == 2 -> text = text.uppercase()
            word.casing == 1 || sentenceStart -> text = text.replaceFirstChar { it.uppercase() }
        }
        sentenceStart = word.punctuation == "." || word.punctuation == "?"
        text + word.punctuation
    }.joinToString(" ")
}

private fun org.json.JSONArray.toStringArray(): Array<String> =
    Array(length()) { index -> getString(index) }
