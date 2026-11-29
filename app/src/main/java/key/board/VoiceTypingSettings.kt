package key.board

import android.content.Context

internal object VoiceTypingSettings {
    const val FILE_NAME = "voice_typing_preferences"
    const val KEY_PCEC_ENABLED = "pcec_enabled"
    const val KEY_VAD_ENABLED = "vad_enabled"

    fun pcecEnabled(context: Context): Boolean =
        preferences(context).getBoolean(KEY_PCEC_ENABLED, true)

    fun vadEnabled(context: Context): Boolean =
        preferences(context).getBoolean(KEY_VAD_ENABLED, false)

    private fun preferences(context: Context) =
        context.getSharedPreferences(FILE_NAME, Context.MODE_PRIVATE)
}
