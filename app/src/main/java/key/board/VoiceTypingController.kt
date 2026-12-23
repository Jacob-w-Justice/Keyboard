package key.board

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.SystemClock
import android.util.Log
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.floor
import kotlin.math.max

/**
 * Captures mono PCM16 on a dedicated producer thread, resamples to 16 kHz float PCM,
 * and streams it via a thread-safe queue into the bundled ASR4ALL Medium ExecuTorch worker.
 */
internal class VoiceTypingController(
    private val context: android.content.Context
) {
    interface Listener {
        fun onStarted()
        fun onAmplitude(level: Float)
        fun onRawPartial(generation: Int, text: String)
        fun onProcessedPartial(generation: Int, text: String)
        fun onFinished(generation: Int, text: String)
        fun onError(message: String)
    }

    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private val stopRequested = AtomicBoolean(false)
    private val requestedGeneration = AtomicInteger(0)
    @Volatile private var requestedSentenceStart = true
    @Volatile private var recorder: AudioRecord? = null
    @Volatile private var running = false

    fun resetUtterance(sentenceStart: Boolean): Int {
        requestedSentenceStart = sentenceStart
        return requestedGeneration.incrementAndGet()
    }

    fun start(listener: Listener, initialSentenceStart: Boolean = true) {
        check(!running) { "Voice typing is already active." }
        running = true
        stopRequested.set(false)
        requestedSentenceStart = initialSentenceStart
        val startGeneration = requestedGeneration.get()

        val pcmQueue = LinkedBlockingQueue<FloatArray>()
        var audioThread: Thread? = null
        var activeRecorder: AudioRecord? = null

        audioThread = Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_AUDIO)
            try {
                val initialized = createRecorder()
                activeRecorder = initialized.first
                val sampleRate = initialized.second
                recorder = activeRecorder
                activeRecorder.startRecording()
                if (activeRecorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
                    return@Thread
                }

                val resampler = StreamingResampler(sampleRate, TARGET_SAMPLE_RATE)
                val readBuffer = ShortArray(max(320, sampleRate / 50))
                val pcmFloats = FloatArray(readBuffer.size)

                while (!stopRequested.get() && activeRecorder?.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    val count = activeRecorder?.read(readBuffer, 0, readBuffer.size, AudioRecord.READ_BLOCKING) ?: -1
                    if (count < 0) {
                        if (!stopRequested.get()) {
                            // error reading
                        }
                        break
                    }
                    if (count == 0) continue
                    var peak = 0f
                    for (i in 0 until count) {
                        val sample = readBuffer[i] / 32768f
                        pcmFloats[i] = sample
                        peak = max(peak, kotlin.math.abs(sample))
                    }
                    val currentPeak = peak
                    if (running) {
                        try {
                            listener.onAmplitude(currentPeak)
                        } catch (_: Throwable) {}
                    }
                    val resampled = resampler.append(pcmFloats, count)
                    for (block in resampled) {
                        pcmQueue.offer(block)
                    }
                }
            } catch (t: Throwable) {
                if (!stopRequested.get()) {
                    try {
                        listener.onError(t.message ?: t.javaClass.simpleName)
                    } catch (_: Throwable) {}
                }
            } finally {
                pcmQueue.offer(FloatArray(0)) // sentinel
            }
        }, "ASR-AudioProducer").also { it.start() }

        worker.execute {
            var engine: Asr4AllMediumEngine? = null
            var activeGeneration = startGeneration
            try {
                val pcecEnabled = VoiceTypingSettings.pcecEnabled(context)
                val vadEnabled = VoiceTypingSettings.vadEnabled(context)
                val activeEngine = Asr4AllMediumEngine.load(context, pcecEnabled, vadEnabled)
                engine = activeEngine
                if (!requestedSentenceStart) {
                    activeEngine.resetSession(sentenceStart = false)
                }
                if (stopRequested.get()) {
                    listener.onFinished(requestedGeneration.get(), "")
                    return@execute
                }

                var attempts = 0
                while (recorder == null && !stopRequested.get() && attempts < 50) {
                    Thread.sleep(20)
                    attempts++
                }
                if (recorder == null && !stopRequested.get()) {
                    error("Android did not start microphone capture.")
                }
                listener.onStarted()

                var lastPublishedLiveText = ""
                var vadSamples = 0
                var vadHasDetectedSpeech = false

                fun syncUtteranceReset() {
                    val targetGen = requestedGeneration.get()
                    if (targetGen != activeGeneration) {
                        activeEngine.resetSession(requestedSentenceStart)
                        activeGeneration = targetGen
                        lastPublishedLiveText = ""
                        vadSamples = 0
                    }
                }

                fun publishLive(liveText: String) {
                    if (liveText.isNotBlank() && liveText != lastPublishedLiveText) {
                        lastPublishedLiveText = liveText
                        listener.onProcessedPartial(activeGeneration, liveText)
                    }
                }
                fun sendToAsr(samples: FloatArray) {
                    activeEngine.accept(samples, ::publishLive)
                }

                val vadWindow = FloatArray(VAD_WINDOW_SAMPLES)
                fun acceptResampledAudio(samples: FloatArray) {
                    if (samples.isEmpty()) return
                    if (!vadEnabled || vadHasDetectedSpeech) {
                        sendToAsr(samples)
                        return
                    }
                    var sourceOffset = 0
                    while (sourceOffset < samples.size) {
                        val copied = minOf(VAD_WINDOW_SAMPLES - vadSamples, samples.size - sourceOffset)
                        System.arraycopy(samples, sourceOffset, vadWindow, vadSamples, copied)
                        sourceOffset += copied
                        vadSamples += copied
                        if (vadSamples == VAD_WINDOW_SAMPLES) {
                            val speech = activeEngine.detectSpeech(vadWindow).any { it >= VAD_SPEECH_THRESHOLD }
                            vadSamples = 0
                            if (speech) {
                                vadHasDetectedSpeech = true
                                sendToAsr(vadWindow.copyOf())
                                if (sourceOffset < samples.size) {
                                    sendToAsr(samples.copyOfRange(sourceOffset, samples.size))
                                }
                                return
                            }
                        }
                    }
                }

                while (!stopRequested.get() || !pcmQueue.isEmpty()) {
                    val chunk = pcmQueue.poll(50, java.util.concurrent.TimeUnit.MILLISECONDS) ?: continue
                    if (chunk.isEmpty()) break
                    syncUtteranceReset()
                    acceptResampledAudio(chunk)
                }
                syncUtteranceReset()
                if (vadEnabled && vadSamples > 0) {
                    val tail = vadWindow.copyOf(vadSamples)
                    val padded = FloatArray(VAD_WINDOW_SAMPLES)
                    System.arraycopy(tail, 0, padded, 0, tail.size)
                    val speech = activeEngine.detectSpeech(padded).any { it >= VAD_SPEECH_THRESHOLD }
                    if (speech || vadHasDetectedSpeech) sendToAsr(tail)
                }
                val transcript = activeEngine.finish { }
                listener.onFinished(
                    activeGeneration,
                    if (pcecEnabled) transcript.processed ?: transcript.raw else transcript.raw
                )
            } catch (error: Throwable) {
                if (!stopRequested.get()) {
                    listener.onError(error.message ?: error.javaClass.simpleName)
                } else {
                    try {
                        val targetGen = requestedGeneration.get()
                        if (targetGen != activeGeneration) {
                            engine?.resetSession(requestedSentenceStart)
                            activeGeneration = targetGen
                        }
                        val transcript = engine?.finish { text -> listener.onRawPartial(activeGeneration, text) }
                        listener.onFinished(
                            activeGeneration,
                            if (VoiceTypingSettings.pcecEnabled(context)) {
                                transcript?.processed ?: transcript?.raw.orEmpty()
                            } else {
                                transcript?.raw.orEmpty()
                            }
                        )
                    } catch (finishError: Throwable) {
                        listener.onError(finishError.message ?: finishError.javaClass.simpleName)
                    }
                }
            } finally {
                try {
                    audioThread?.join(1000)
                } catch (_: Throwable) {
                }
                recorder = null
                try {
                    activeRecorder?.let {
                        if (it.recordingState == AudioRecord.RECORDSTATE_RECORDING) it.stop()
                        it.release()
                    }
                } catch (_: Throwable) {
                }
                engine?.close()
                running = false
            }
        }
    }

    fun stop() {
        stopRequested.set(true)
        try {
            recorder?.let { active ->
                if (active.recordingState == AudioRecord.RECORDSTATE_RECORDING) active.stop()
            }
        } catch (_: IllegalStateException) {
        }
    }

    fun release() {
        stop()
        worker.shutdown()
    }

    @SuppressLint("MissingPermission")
    private fun createRecorder(): Pair<AudioRecord, Int> {
        val rates = intArrayOf(TARGET_SAMPLE_RATE, 48_000, 44_100, 32_000)
        var lastFailure: Throwable? = null
        for (rate in rates.distinct()) {
            val minimum = AudioRecord.getMinBufferSize(
                rate,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
            if (minimum <= 0) continue
            val candidate = try {
                AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    rate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    max(minimum * 4, rate * 2)
                )
            } catch (error: Throwable) {
                lastFailure = error
                continue
            }
            if (candidate.state == AudioRecord.STATE_INITIALIZED) return candidate to rate
            candidate.release()
        }
        throw IllegalStateException("Unable to initialize mono microphone capture.", lastFailure)
    }

    private class StreamingResampler(
        private val inputRate: Int,
        private val outputRate: Int
    ) {
        private var pending = FloatArray(0)
        private var sourcePosition = 0.0
        private val step = inputRate.toDouble() / outputRate

        fun append(samples: FloatArray, count: Int): List<FloatArray> {
            if (count == 0) return emptyList()
            val combined = FloatArray(pending.size + count)
            System.arraycopy(pending, 0, combined, 0, pending.size)
            System.arraycopy(samples, 0, combined, pending.size, count)
            if (inputRate == outputRate) {
                pending = FloatArray(0)
                sourcePosition = 0.0
                return listOf(combined)
            }

            val output = FloatArray((combined.size * outputRate / inputRate + 4).coerceAtLeast(1))
            var outputCount = 0
            while (sourcePosition + 1.0 < combined.size) {
                val left = floor(sourcePosition).toInt()
                val fraction = (sourcePosition - left).toFloat()
                output[outputCount++] = combined[left] * (1f - fraction) + combined[left + 1] * fraction
                sourcePosition += step
            }
            val consumed = floor(sourcePosition).toInt().coerceIn(0, combined.size - 1)
            pending = combined.copyOfRange(consumed, combined.size)
            sourcePosition -= consumed
            return if (outputCount == 0) emptyList() else listOf(output.copyOf(outputCount))
        }
    }

    private companion object {
        const val TARGET_SAMPLE_RATE = 16_000
        const val VAD_WINDOW_SAMPLES = TARGET_SAMPLE_RATE
        const val VAD_SPEECH_THRESHOLD = 0.5f
    }
}
