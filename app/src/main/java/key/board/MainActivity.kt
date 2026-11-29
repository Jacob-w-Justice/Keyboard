package key.board

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.edit
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.slider.Slider

class MainActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_OPEN_VOICE_TYPING = "key.board.OPEN_VOICE_TYPING"
        const val EXTRA_REQUEST_AUDIO_PERMISSION = "key.board.REQUEST_AUDIO_PERMISSION"
        private const val AUDIO_PERMISSION_REQUEST = 42
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)

        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { view, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        val voiceTypingMenu = findViewById<View>(R.id.voiceTypingMenu)
        val voiceTypingPanel = findViewById<View>(R.id.voiceTypingPanel)
        val voiceTypingChevron = findViewById<TextView>(R.id.voiceTypingChevron)
        voiceTypingMenu.setOnClickListener {
            toggleVoiceTypingMenu(voiceTypingMenu, voiceTypingPanel, voiceTypingChevron)
        }
        val voiceSettings = getSharedPreferences(VoiceTypingSettings.FILE_NAME, MODE_PRIVATE)
        val pcecSwitch = findViewById<com.google.android.material.materialswitch.MaterialSwitch>(R.id.voicePcecSwitch)
        val vadSwitch = findViewById<com.google.android.material.materialswitch.MaterialSwitch>(R.id.voiceVadSwitch)
        pcecSwitch.isChecked = voiceSettings.getBoolean(VoiceTypingSettings.KEY_PCEC_ENABLED, true)
        vadSwitch.isChecked = voiceSettings.getBoolean(VoiceTypingSettings.KEY_VAD_ENABLED, false)
        pcecSwitch.setOnCheckedChangeListener { _, enabled ->
            voiceSettings.edit { putBoolean(VoiceTypingSettings.KEY_PCEC_ENABLED, enabled) }
        }
        vadSwitch.setOnCheckedChangeListener { _, enabled ->
            voiceSettings.edit { putBoolean(VoiceTypingSettings.KEY_VAD_ENABLED, enabled) }
        }

        if (intent.getBooleanExtra(EXTRA_REQUEST_AUDIO_PERMISSION, false)) {
            requestAudioPermission()
        }

        if (intent.getBooleanExtra(EXTRA_OPEN_VOICE_TYPING, false)) {
            expandVoiceTypingMenu(voiceTypingMenu, voiceTypingPanel, voiceTypingChevron)
        }

        val themePreferences = getSharedPreferences(KeyboardThemePreferences.FILE_NAME, MODE_PRIVATE)
        val colorWheel = findViewById<ColorWheelView>(R.id.keyboardColorWheel)
        val saturationSlider = findViewById<Slider>(R.id.saturationSlider).apply { stepSize = 0f }
        val brightnessSlider = findViewById<Slider>(R.id.brightnessSlider).apply { stepSize = 0f }
        val preview = findViewById<KeyboardPreviewView>(R.id.keyboardPreview)
        var updatingControls = false
        var selectedHsv = FloatArray(3)

        fun defaultKeyColor(): Int {
            val nightMode = (resources.configuration.uiMode and
                android.content.res.Configuration.UI_MODE_NIGHT_MASK) ==
                android.content.res.Configuration.UI_MODE_NIGHT_YES
            return if (nightMode) Color.rgb(49, 51, 59) else Color.WHITE
        }

        fun syncColor(color: Int, persist: Boolean, hsvOverride: FloatArray? = null) {
            val hsv = hsvOverride?.copyOf() ?: FloatArray(3).also { Color.colorToHSV(color, it) }
            selectedHsv = hsv.copyOf()
            updatingControls = true
            try {
                colorWheel.selectedColor = color
                saturationSlider.value = hsv[1] * 100f
                brightnessSlider.value = hsv[2] * 100f
            } finally {
                updatingControls = false
            }
            if (persist) themePreferences.edit { putInt(KeyboardThemePreferences.KEY_COLOR, color) }
            preview.invalidate()
        }

        fun refreshColorPicker() {
            val color = themePreferences.getInt(KeyboardThemePreferences.KEY_COLOR, defaultKeyColor())
            syncColor(color, persist = false)
        }

        refreshColorPicker()
        colorWheel.onColorSelected = { color ->
            syncColor(color, persist = true)
        }
        saturationSlider.addOnChangeListener { _, value, fromUser ->
            if (!updatingControls && fromUser) {
                val hsv = selectedHsv.copyOf()
                hsv[1] = value / 100f
                syncColor(Color.HSVToColor(hsv), persist = true, hsvOverride = hsv)
            }
        }
        brightnessSlider.addOnChangeListener { _, value, fromUser ->
            if (!updatingControls && fromUser) {
                val hsv = selectedHsv.copyOf()
                hsv[2] = value / 100f
                syncColor(Color.HSVToColor(hsv), persist = true, hsvOverride = hsv)
            }
        }

        val previewFrame = findViewById<View>(R.id.keyboardPreviewFrame)
        val previewEditButton = findViewById<View>(R.id.previewResizeButton)
        val previewResizeHandle = findViewById<View>(R.id.previewResizeHandle)
        preview.setOnClickListener {
            if (previewResizeHandle.visibility != View.VISIBLE) {
                previewEditButton.visibility = View.VISIBLE
            }
        }
        previewEditButton.setOnClickListener {
            previewEditButton.visibility = View.GONE
            previewResizeHandle.visibility = View.VISIBLE
        }

        var dragStartY = 0f
        var dragStartHeight = preview.previewKeyHeightDp
        var didResize = false
        previewResizeHandle.setOnTouchListener { handle, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    dragStartY = event.rawY
                    dragStartHeight = preview.previewKeyHeightDp
                    didResize = false
                    handle.parent?.requestDisallowInterceptTouchEvent(true)
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val upwardDeltaDp = ((dragStartY - event.rawY) /
                        resources.displayMetrics.density).toInt()
                    if (kotlin.math.abs(upwardDeltaDp) > 1) didResize = true
                    if (didResize) {
                        preview.previewKeyHeightDp = (dragStartHeight + upwardDeltaDp).coerceIn(
                            KeyboardThemePreferences.MIN_KEY_HEIGHT_DP,
                            KeyboardThemePreferences.MAX_KEY_HEIGHT_DP
                        )
                        previewFrame.requestLayout()
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    handle.parent?.requestDisallowInterceptTouchEvent(false)
                    if (didResize) {
                        themePreferences.edit {
                            putInt(KeyboardThemePreferences.KEY_HEIGHT_DP, preview.previewKeyHeightDp)
                        }
                    } else {
                        previewResizeHandle.visibility = View.GONE
                        previewEditButton.visibility = View.GONE
                    }
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    handle.parent?.requestDisallowInterceptTouchEvent(false)
                    if (didResize) {
                        themePreferences.edit {
                            putInt(KeyboardThemePreferences.KEY_HEIGHT_DP, preview.previewKeyHeightDp)
                        }
                    }
                    true
                }
                else -> false
            }
        }

        findViewById<View>(R.id.btnResetTheme).setOnClickListener {
            themePreferences.edit { remove(KeyboardThemePreferences.KEY_COLOR) }
            refreshColorPicker()
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.getBooleanExtra(EXTRA_REQUEST_AUDIO_PERMISSION, false)) {
            requestAudioPermission()
        }
        if (intent.getBooleanExtra(EXTRA_OPEN_VOICE_TYPING, false)) {
            expandVoiceTypingMenu(
                findViewById(R.id.voiceTypingMenu),
                findViewById(R.id.voiceTypingPanel),
                findViewById(R.id.voiceTypingChevron)
            )
        }
    }

    private fun toggleVoiceTypingMenu(menu: View, panel: View, chevron: TextView) {
        if (panel.visibility == View.VISIBLE) {
            panel.visibility = View.GONE
            chevron.text = "›"
            menu.contentDescription = getString(R.string.voice_typing_expand)
            menu.isSelected = false
        } else {
            expandVoiceTypingMenu(menu, panel, chevron)
        }
    }

    private fun expandVoiceTypingMenu(menu: View, panel: View, chevron: TextView) {
        panel.visibility = View.VISIBLE
        chevron.text = "⌄"
        menu.contentDescription = getString(R.string.voice_typing_collapse)
        menu.isSelected = true
        val scrollView = findViewById<ScrollView>(R.id.main)
        scrollView.post {
            scrollView.smoothScrollTo(0, panel.top.coerceAtLeast(0))
            flashVoicePanel(panel, flashesRemaining = 2)
        }
    }

    private fun flashVoicePanel(panel: View, flashesRemaining: Int) {
        if (flashesRemaining <= 0) {
            panel.alpha = 1f
            return
        }
        panel.animate().cancel()
        panel.alpha = 1f
        panel.animate()
            .alpha(0.48f)
            .setDuration(180)
            .withEndAction {
                panel.animate()
                    .alpha(1f)
                    .setDuration(180)
                    .withEndAction { flashVoicePanel(panel, flashesRemaining - 1) }
                    .start()
            }
            .start()
    }

    private fun requestAudioPermission() {
        if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) !=
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(android.Manifest.permission.RECORD_AUDIO), AUDIO_PERMISSION_REQUEST)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == AUDIO_PERMISSION_REQUEST && grantResults.firstOrNull() ==
            android.content.pm.PackageManager.PERMISSION_GRANTED
        ) {
            android.widget.Toast.makeText(this, R.string.voice_permission_granted, android.widget.Toast.LENGTH_SHORT).show()
        }
    }

}
