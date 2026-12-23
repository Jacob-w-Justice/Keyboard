package key.board

import android.annotation.SuppressLint
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.InsetDrawable
import android.graphics.drawable.RippleDrawable
import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.content.SharedPreferences
import android.inputmethodservice.InputMethodService
import android.media.AudioManager
import android.os.Handler
import android.os.SystemClock
import android.util.Log
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.util.TypedValue
import android.view.inputmethod.EditorInfo
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat

class KeyboardService : InputMethodService() {

    private enum class Mode {
        LETTERS,
        SYMBOLS_1,
        SYMBOLS_2
    }

    private var currentMode = Mode.LETTERS
    private var isShifted = false
    private var isCapsLock = false
    private var lastShiftPressTime = 0L

    private var keyboardContainer: FrameLayout? = null
    private val keyViews = mutableMapOf<String, TextView>()

    private val repeatHandler = Handler(Looper.getMainLooper())
    private val themePreferences by lazy {
        getSharedPreferences(KeyboardThemePreferences.FILE_NAME, MODE_PRIVATE)
    }
    private var colorUpdateRunnable: Runnable? = null
    private val themePreferenceListener =
        SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
            if (key == KeyboardThemePreferences.KEY_COLOR ||
                key == KeyboardThemePreferences.KEY_HEIGHT_DP
            ) {
                colorUpdateRunnable?.let(repeatHandler::removeCallbacks)
                colorUpdateRunnable = Runnable {
                    keyboardContainer?.setBackgroundColor(keyboardSurfaceColor())
                    window?.window?.navigationBarColor = keyboardSurfaceColor()
                    window?.window?.let { keyboardWindow ->
                        WindowCompat.getInsetsController(keyboardWindow, keyboardWindow.decorView)
                            .isAppearanceLightNavigationBars =
                            isLightColor(keyboardSurfaceColor())
                    }
                    renderKeyboard()
                }
                repeatHandler.postDelayed(colorUpdateRunnable!!, 70)
            }
        }
    private var backspaceRunnable: Runnable? = null
    private var audioManager: AudioManager? = null
    private var voiceTypingController: VoiceTypingController? = null
    private var voiceTypingStarting = false
    private var voiceTypingActive = false
    private var voiceComposingActive = false
    private var voiceUtteranceGeneration = 0
    private var voiceMicView: VoiceWaveformView? = null
    private var lastBottomPadding = -1
    private val keyHeight: Int
        get() = themePreferences.getInt(
            KeyboardThemePreferences.KEY_HEIGHT_DP,
            KeyboardThemePreferences.DEFAULT_KEY_HEIGHT_DP
        ).coerceIn(KeyboardThemePreferences.MIN_KEY_HEIGHT_DP, KeyboardThemePreferences.MAX_KEY_HEIGHT_DP)

    override fun onCreate() {
        super.onCreate()
        audioManager = getSystemService(AUDIO_SERVICE) as? AudioManager
        themePreferences.registerOnSharedPreferenceChangeListener(themePreferenceListener)
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        keyboardContainer?.setBackgroundColor(keyboardSurfaceColor())
        window?.window?.let { keyboardWindow ->
            keyboardWindow.navigationBarColor = keyboardSurfaceColor()
            WindowCompat.getInsetsController(keyboardWindow, keyboardWindow.decorView)
                .isAppearanceLightNavigationBars = isLightColor(keyboardSurfaceColor())
        }
        renderKeyboard()
    }

    @Suppress("DEPRECATION")
    override fun onConfigureWindow(win: Window, isFullscreen: Boolean, isCandidatesOnly: Boolean) {
        super.onConfigureWindow(win, isFullscreen, isCandidatesOnly)
        WindowCompat.setDecorFitsSystemWindows(win, false)
        win.navigationBarColor = keyboardSurfaceColor()
        val controller = WindowCompat.getInsetsController(win, win.decorView)
        controller.isAppearanceLightNavigationBars = isLightColor(keyboardSurfaceColor())
    }

    override fun onCreateInputView(): View {
        val container = FrameLayout(this).apply {
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
            setBackgroundColor(keyboardSurfaceColor())
        }
        keyboardContainer = container

        // Determine initial padding based on navigation mode to avoid an initial frame overlap
        val initialIsButton = isButtonNavigation(null)
        val initialPadding = if (initialIsButton) getSystemNavigationBarHeight() else dp(12)
        lastBottomPadding = initialPadding
        container.setPadding(0, 0, 0, initialPadding)

        ViewCompat.setOnApplyWindowInsetsListener(container) { v, insets ->
            applyNavigationInsets(v, insets)
            insets
        }

        renderKeyboard()
        return container
    }

    private fun applyNavigationInsets(container: View, insets: WindowInsetsCompat) {
        val isButtonMode = isButtonNavigation(insets)
        val navBars = insets.getInsets(WindowInsetsCompat.Type.navigationBars())

        val bottomPadding = if (isButtonMode) {
            if (navBars.bottom > 0) navBars.bottom else getSystemNavigationBarHeight()
        } else {
            maxOf(navBars.bottom, dp(12))
        }

        if (bottomPadding != lastBottomPadding) {
            lastBottomPadding = bottomPadding
            container.setPadding(0, 0, 0, bottomPadding)
            container.requestLayout()
        }
    }

    private fun isButtonNavigation(insets: WindowInsetsCompat?): Boolean {
        if (insets != null) {
            val tappableBottom = insets.getInsets(WindowInsetsCompat.Type.tappableElement()).bottom
            if (tappableBottom > 0) return true
        }

        try {
            val mode = Settings.Secure.getInt(contentResolver, "navigation_mode", -1)
            if ((mode == 0) || (mode == 1)) return true
            if (mode == 2) return false
        } catch (_: Exception) {}

        if (insets != null) {
            val navBars = insets.getInsets(WindowInsetsCompat.Type.navigationBars())
            if (navBars.bottom >= dp(36)) return true
        }

        return false
    }

    @SuppressLint("DiscouragedApi", "InternalInsetResource")
    private fun getSystemNavigationBarHeight(): Int {
        val resId = resources.getIdentifier("navigation_bar_height", "dimen", "android")
        return if (resId > 0) resources.getDimensionPixelSize(resId) else dp(48)
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        if (voiceTypingActive || voiceTypingStarting) {
            voiceComposingActive = false
            voiceUtteranceGeneration = voiceTypingController?.resetUtterance(shouldCapitalizeAtCursor())
                ?: (voiceUtteranceGeneration + 1)
        }
        if (!restarting) {
            currentMode = Mode.LETTERS
            isShifted = false
            isCapsLock = false
            renderKeyboard()
        }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        renderKeyboard()
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int
    ) {
        super.onUpdateSelection(
            oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd
        )
        if (voiceTypingActive) {
            if (voiceComposingActive) {
                val composingCleared = candidatesStart < 0 || candidatesEnd <= candidatesStart
                val selectionMoved = newSelStart != newSelEnd || newSelStart != candidatesEnd
                if (composingCleared || selectionMoved) {
                    onVoiceCursorOrEditOccurred()
                }
            } else if (oldSelStart != newSelStart || oldSelEnd != newSelEnd) {
                voiceUtteranceGeneration = voiceTypingController?.resetUtterance(shouldCapitalizeAtCursor())
                    ?: (voiceUtteranceGeneration + 1)
            }
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        stopVoiceTyping()
    }

    override fun onWindowHidden() {
        super.onWindowHidden()
        stopVoiceTyping()
    }

    private fun stopVoiceTyping() {
        if (voiceTypingStarting || voiceTypingActive || voiceTypingController != null) {
            voiceTypingController?.stop()
            voiceTypingStarting = false
            voiceTypingActive = false
            updateVoiceMicState()
        }
    }

    private fun renderKeyboard() {
        val container = keyboardContainer ?: return
        voiceMicView = null
        container.removeAllViews()
        keyViews.clear()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val padV = dp(3)
            setPadding(0, padV, 0, padV)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        }

        when (currentMode) {
            Mode.LETTERS -> buildLettersLayout(root)
            Mode.SYMBOLS_1 -> buildSymbols1Layout(root)
            Mode.SYMBOLS_2 -> buildSymbols2Layout(root)
        }

        container.addView(root)
    }

    private fun addKeyboardToolbar(parent: LinearLayout) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        addKey(row, "⌬", 1.3f, isFunctionKey = true) {
            startActivity(
                Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            )
        }
        row.addView(View(this), LinearLayout.LayoutParams(0, dp(keyHeight), 7.4f))

        val voiceView = VoiceWaveformView(this).apply {
            textColor = readableTextColor(brightestKeyColor())
            background = createKeyBackground(isFunctionKey = true, isHighlighted = true)
            isClickable = true
            isFocusable = false
            isVoiceActive = voiceTypingActive
            setOnTouchListener { v, event ->
                when (event.action) {
                    MotionEvent.ACTION_DOWN -> {
                        v.isPressed = true
                        triggerFeedback(v)
                        toggleVoiceTyping()
                        true
                    }
                    MotionEvent.ACTION_UP -> {
                        v.isPressed = false
                        v.performClick()
                        true
                    }
                    MotionEvent.ACTION_CANCEL -> {
                        v.isPressed = false
                        true
                    }
                    else -> false
                }
            }
        }
        val params = LinearLayout.LayoutParams(0, dp(keyHeight), 1.3f)
        row.addView(voiceView, params)
        voiceMicView = voiceView
        parent.addView(row, rowLayoutParams())
    }

    private fun buildLettersLayout(parent: LinearLayout) {
        addKeyboardToolbar(parent)
        val rowNumbers = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")
        addSimpleRow(parent, rowNumbers)

        val row1 = listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p")
        addSimpleRow(parent, row1)

        val row2 = listOf("a", "s", "d", "f", "g", "h", "j", "k", "l")
        addIndentedRow(parent, row2)

        val row3 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        val shiftLabel = when {
            isCapsLock -> "⇧"
            isShifted -> "⇪"
            else -> "⇧"
        }
        addKey(
            row = row3,
            label = shiftLabel,
            weight = 1.5f,
            isFunctionKey = true,
            isHighlighted = isShifted || isCapsLock
        ) {
            val now = System.currentTimeMillis()
            if ((now - lastShiftPressTime) < 350) {
                isCapsLock = !isCapsLock
                isShifted = isCapsLock
            } else {
                if (isCapsLock) {
                    isCapsLock = false
                    isShifted = false
                } else {
                    isShifted = !isShifted
                }
            }
            lastShiftPressTime = now
            updateLetterLabels()
            renderKeyboard()
        }

        val row3Letters = listOf("z", "x", "c", "v", "b", "n", "m")
        for (char in row3Letters) {
            val display = if (isShifted || isCapsLock) char.uppercase() else char
            addKey(row3, display, 1.0f) {
                commitText(display)
                if (isShifted && !isCapsLock) {
                    isShifted = false
                    updateLetterLabels()
                    renderKeyboard()
                }
            }
        }

        addBackspaceKey(row3, 1.5f)
        parent.addView(row3, rowLayoutParams())
        buildBottomRow(parent, modeSwitchLabel = "?123") {
            currentMode = Mode.SYMBOLS_1
            renderKeyboard()
        }
    }

    private fun buildSymbols1Layout(parent: LinearLayout) {
        addKeyboardToolbar(parent)
        addSimpleRow(parent, listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"))
        addSimpleRow(parent, listOf("!", "@", "#", "$", "%", "^", "&", "*", "(", ")"))
        addSimpleRow(parent, listOf("+", "×", "-", "÷", "=", "/", "<", ">", "[", "]"))

        val row4 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        addKey(row4, "=\\<", 1.5f, isFunctionKey = true) {
            currentMode = Mode.SYMBOLS_2
            renderKeyboard()
        }
        val symbolsRow3 = listOf("¡", "¿", "'", "\"", ";", ":", "?")
        for (sym in symbolsRow3) {
            addKey(row4, sym, 1.0f) { commitText(sym) }
        }
        addBackspaceKey(row4, 1.5f)
        parent.addView(row4, rowLayoutParams())

        // Bottom row: ABC, comma, space, period, Enter
        buildBottomRow(parent, modeSwitchLabel = "ABC") {
            currentMode = Mode.LETTERS
            renderKeyboard()
        }
    }

    private fun buildSymbols2Layout(parent: LinearLayout) {
        addKeyboardToolbar(parent)
        addSimpleRow(parent, listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"))
        addSimpleRow(parent, listOf("ℏ", "ℓ", "℮", "Δ", "δ", "λ", "ν", "ρ", "σ", "φ"))
        addSimpleRow(parent, listOf("ψ", "θ", "Ω", "μ", "ε", "∫", "∮", "∑", "∏", "∂"))

        val row4 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        addKey(row4, "=\\<", 1.5f, isFunctionKey = true) {
            currentMode = Mode.SYMBOLS_1
            renderKeyboard()
        }
        for (symbol in listOf("∇", "√", "≠", "≈", "≤", "π", "°")) {
            addKey(row4, symbol, 1.0f) { commitText(symbol) }
        }
        addBackspaceKey(row4, 1.5f)
        parent.addView(row4, rowLayoutParams())

        buildBottomRow(parent, modeSwitchLabel = "ABC") {
            currentMode = Mode.LETTERS
            renderKeyboard()
        }
    }

    private fun buildBottomRow(
        parent: LinearLayout,
        modeSwitchLabel: String,
        onModeSwitch: () -> Unit
    ) {
        val bottomRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }

        addKey(bottomRow, modeSwitchLabel, 1.4f, isFunctionKey = true) {
            onModeSwitch()
        }
        addKey(bottomRow, ",", 0.8f, isFunctionKey = true) {
            commitText(",")
        }
        addKey(bottomRow, "space", 5.0f) {
            commitText(" ")
        }
        addKey(bottomRow, ".", 0.8f, isFunctionKey = true) {
            commitText(".")
        }

        val actionLabel = getActionLabel()
        addKey(bottomRow, actionLabel, 2.0f, isFunctionKey = true, isHighlighted = true) {
            handleEnterAction()
        }

        parent.addView(bottomRow, rowLayoutParams())
    }

    private fun addSimpleRow(parent: LinearLayout, items: List<String>, weight: Float = 1.0f) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        for (item in items) {
            val isLetter = (item.length == 1) && item[0].isLetter()
            val display = if ((currentMode == Mode.LETTERS) && (isShifted || isCapsLock) && isLetter) {
                item.uppercase()
            } else {
                item
            }
            addKey(
                row = row,
                label = display,
                weight = weight
            ) {
                commitText(display)
                if ((currentMode == Mode.LETTERS) && isShifted && !isCapsLock && isLetter) {
                    isShifted = false
                    updateLetterLabels()
                    renderKeyboard()
                }
            }
        }
        parent.addView(row, rowLayoutParams())
    }

    private fun addIndentedRow(parent: LinearLayout, items: List<String>) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        val spacerLeft = View(this).apply {
            isClickable = true
            setOnTouchListener { v, event ->
                when (event.action) {
                    MotionEvent.ACTION_DOWN -> {
                        val target = keyViews["a"] ?: keyViews["A"]
                        target?.isPressed = true
                        target?.let { triggerFeedback(it) }
                        val display = if ((currentMode == Mode.LETTERS) && (isShifted || isCapsLock)) "A" else "a"
                        commitText(display)
                        if ((currentMode == Mode.LETTERS) && isShifted && !isCapsLock) {
                            isShifted = false
                            updateLetterLabels()
                            renderKeyboard()
                        }
                        true
                    }
                    MotionEvent.ACTION_UP -> {
                        (keyViews["a"] ?: keyViews["A"])?.isPressed = false
                        v.performClick()
                        true
                    }
                    MotionEvent.ACTION_CANCEL -> {
                        (keyViews["a"] ?: keyViews["A"])?.isPressed = false
                        true
                    }
                    else -> false
                }
            }
        }
        row.addView(spacerLeft, LinearLayout.LayoutParams(0, dp(keyHeight), 0.5f))

        for (item in items) {
            val display = if ((currentMode == Mode.LETTERS) && (isShifted || isCapsLock)) {
                item.uppercase()
            } else {
                item
            }
            addKey(row, display, 1.0f) {
                commitText(display)
                if ((currentMode == Mode.LETTERS) && isShifted && !isCapsLock) {
                    isShifted = false
                    updateLetterLabels()
                    renderKeyboard()
                }
            }
        }

        val spacerRight = View(this).apply {
            isClickable = true
            setOnTouchListener { v, event ->
                when (event.action) {
                    MotionEvent.ACTION_DOWN -> {
                        val target = keyViews["l"] ?: keyViews["L"]
                        target?.isPressed = true
                        target?.let { triggerFeedback(it) }
                        val display = if ((currentMode == Mode.LETTERS) && (isShifted || isCapsLock)) "L" else "l"
                        commitText(display)
                        if ((currentMode == Mode.LETTERS) && isShifted && !isCapsLock) {
                            isShifted = false
                            updateLetterLabels()
                            renderKeyboard()
                        }
                        true
                    }
                    MotionEvent.ACTION_UP -> {
                        (keyViews["l"] ?: keyViews["L"])?.isPressed = false
                        v.performClick()
                        true
                    }
                    MotionEvent.ACTION_CANCEL -> {
                        (keyViews["l"] ?: keyViews["L"])?.isPressed = false
                        true
                    }
                    else -> false
                }
            }
        }
        row.addView(spacerRight, LinearLayout.LayoutParams(0, dp(keyHeight), 0.5f))

        parent.addView(row, rowLayoutParams())
    }

    private fun addBackspaceKey(row: LinearLayout, weight: Float) {
        val button = TextView(this).apply {
            text = "⌫"
            textSize = 20f
            gravity = Gravity.CENTER
            setTextColor(
                customKeyColor()?.let { readableTextColor(functionKeyColor()) } ?: keyTextColor()
            )
            typeface = Typeface.DEFAULT_BOLD
            background = createKeyBackground(isFunctionKey = true, isHighlighted = false)
            isClickable = true
            isFocusable = false
        }

        button.setOnTouchListener { v, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    v.isPressed = true
                    triggerFeedback(v)
                    doBackspace()
                    val runnable = object : Runnable {
                        override fun run() {
                            doBackspace()
                            triggerFeedback(v)
                            repeatHandler.postDelayed(this, 50)
                        }
                    }
                    backspaceRunnable = runnable
                    repeatHandler.postDelayed(runnable, 400)
                    true
                }
                MotionEvent.ACTION_UP -> {
                    v.isPressed = false
                    backspaceRunnable?.let { repeatHandler.removeCallbacks(it) }
                    backspaceRunnable = null
                    v.performClick()
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    v.isPressed = false
                    backspaceRunnable?.let { repeatHandler.removeCallbacks(it) }
                    backspaceRunnable = null
                    true
                }
                else -> false
            }
        }

        val params = LinearLayout.LayoutParams(0, dp(keyHeight), weight)
        row.addView(button, params)
    }

    private fun addKey(
        row: LinearLayout,
        label: String,
        weight: Float,
        isFunctionKey: Boolean = false,
        isHighlighted: Boolean = false,
        onClick: () -> Unit
    ) {
        val button = TextView(this).apply {
            text = label
            textSize = when {
                label == "space" -> 13f
                label.length > 2 -> 13f
                else -> 18f
            }
            gravity = Gravity.CENTER
            setTextColor(
                when {
                    isHighlighted -> readableTextColor(brightestKeyColor())
                    customKeyColor() != null && isFunctionKey ->
                        readableTextColor(functionKeyColor())
                    customKeyColor() != null -> readableTextColor(customKeyColor()!!)
                    else -> keyTextColor()
                }
            )
            typeface = if (isFunctionKey) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            background = createKeyBackground(isFunctionKey, isHighlighted)
            isClickable = true
            isFocusable = false

            setOnTouchListener { v, event ->
                when (event.action) {
                    MotionEvent.ACTION_DOWN -> {
                        v.isPressed = true
                        triggerFeedback(v)
                        onClick()
                        true
                    }
                    MotionEvent.ACTION_UP -> {
                        v.isPressed = false
                        v.performClick()
                        true
                    }
                    MotionEvent.ACTION_CANCEL -> {
                        v.isPressed = false
                        true
                    }
                    else -> false
                }
            }
        }

        val params = LinearLayout.LayoutParams(0, dp(keyHeight), weight)
        row.addView(button, params)
        keyViews[label] = button
    }

    private fun updateLetterLabels() {
        val uppercase = isShifted || isCapsLock
        for ((key, view) in keyViews) {
            if ((key.length == 1) && key[0].isLetter()) {
                view.text = if (uppercase) key.uppercase() else key.lowercase()
            }
        }
    }

    private fun toggleVoiceTyping() {
        if (voiceTypingStarting || voiceTypingActive) {
            stopVoiceTyping()
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            startActivity(
                Intent(this, MainActivity::class.java)
                    .putExtra(MainActivity.EXTRA_REQUEST_AUDIO_PERMISSION, true)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            )
            return
        }

        resetVoiceTranscriptTracking()
        val initialSentenceStart = shouldCapitalizeAtCursor()
        voiceTypingStarting = true
        voiceTypingController = VoiceTypingController(applicationContext).also { controller ->
            controller.start(
                listener = object : VoiceTypingController.Listener {
                    override fun onStarted() = repeatHandler.post {
                        voiceTypingStarting = false
                        voiceTypingActive = true
                        voiceMicView?.isVoiceActive = true
                    }.let { }

                    override fun onAmplitude(level: Float) = repeatHandler.post {
                        if (voiceTypingActive) {
                            voiceMicView?.setAmplitude(level)
                        }
                    }.let { }

                    override fun onRawPartial(generation: Int, text: String) =
                        postVoiceTranscript(generation, text)

                    override fun onProcessedPartial(generation: Int, text: String) =
                        postVoiceTranscript(generation, text)

                    override fun onFinished(generation: Int, text: String) = repeatHandler.post {
                        voiceTypingStarting = false
                        voiceTypingActive = false
                        voiceMicView?.isVoiceActive = false
                        if (generation == voiceUtteranceGeneration) {
                            finishVoiceTranscript(text)
                        } else {
                            if (voiceComposingActive) {
                                currentInputConnection?.finishComposingText()
                            }
                            resetVoiceTranscriptTracking()
                        }
                        controller.release()
                        if (voiceTypingController === controller) voiceTypingController = null
                    }.let { }

                    override fun onError(message: String) = repeatHandler.post {
                        voiceTypingStarting = false
                        voiceTypingActive = false
                        voiceMicView?.isVoiceActive = false
                        resetVoiceTranscriptTracking()
                        controller.release()
                        if (voiceTypingController === controller) voiceTypingController = null
                        Toast.makeText(applicationContext, message, Toast.LENGTH_LONG).show()
                    }.let { }
                },
                initialSentenceStart = initialSentenceStart
            )
        }
    }

    private fun postVoiceTranscript(generation: Int, text: String) {
        val callbackNs = SystemClock.elapsedRealtimeNanos()
        repeatHandler.post {
            if (generation != voiceUtteranceGeneration) return@post
            if (!voiceTypingActive && !voiceTypingStarting) return@post
            val handlerDelayMs = (SystemClock.elapsedRealtimeNanos() - callbackNs) / 1_000_000L
            val connection = currentInputConnection ?: return@post
            val updateStartedNs = SystemClock.elapsedRealtimeNanos()
            applyVoiceTranscript(connection, text)
            Log.d(
                "VoiceASRLatency",
                "event=inputconnection queue_ms=$handlerDelayMs " +
                    "call_ms=${(SystemClock.elapsedRealtimeNanos() - updateStartedNs) / 1_000_000L} " +
                    "chars=${text.length}"
            )
        }
    }

    private fun applyVoiceTranscript(
        connection: android.view.inputmethod.InputConnection,
        text: String
    ) {
        if (text.isEmpty()) return
        connection.setComposingText(text, 1)
        voiceComposingActive = true
    }

    private fun finishVoiceTranscript(text: String) {
        val connection = currentInputConnection
        if (connection != null) {
            if (text.isNotEmpty()) {
                connection.commitText(text, 1)
            } else if (voiceComposingActive) {
                connection.finishComposingText()
            }
        }
        resetVoiceTranscriptTracking()
    }

    private fun onVoiceCursorOrEditOccurred() {
        if (!voiceTypingActive && !voiceTypingStarting) return
        val connection = currentInputConnection
        if (voiceComposingActive) {
            connection?.finishComposingText()
            voiceComposingActive = false
        }
        voiceUtteranceGeneration = voiceTypingController?.resetUtterance(shouldCapitalizeAtCursor())
            ?: (voiceUtteranceGeneration + 1)
    }

    private fun shouldCapitalizeAtCursor(): Boolean {
        val before = currentInputConnection?.getTextBeforeCursor(64, 0)?.toString() ?: return true
        val trimmedSpaces = before.trimEnd(' ', '\t')
        if (trimmedSpaces.isEmpty()) return true
        val lastChar = trimmedSpaces.last()
        return lastChar == '.' || lastChar == '?' || lastChar == '!' || lastChar == '\n' || lastChar == '\r'
    }

    private fun resetVoiceTranscriptTracking() {
        voiceComposingActive = false
        voiceUtteranceGeneration = 0
    }

    private fun updateVoiceMicState() {
        voiceMicView?.isVoiceActive = voiceTypingActive
    }

    private fun doBackspace() {
        onVoiceCursorOrEditOccurred()
        val conn = currentInputConnection ?: return
        val selected = conn.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            conn.commitText("", 1)
        } else {
            val deleted = conn.deleteSurroundingText(1, 0)
            if (!deleted) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
            }
        }
    }

    private fun commitText(text: String) {
        onVoiceCursorOrEditOccurred()
        currentInputConnection?.commitText(text, 1)
    }

    private fun shouldForceReturnKey(info: EditorInfo?): Boolean {
        val pkg = info?.packageName ?: return false
        return pkg == "com.google.android.apps.messaging" ||
               pkg == "com.google.android.messaging"
    }

    private fun handleEnterAction() {
        onVoiceCursorOrEditOccurred()
        val conn = currentInputConnection ?: return
        val info = currentInputEditorInfo
        if (shouldForceReturnKey(info)) {
            conn.commitText("\n", 1)
            return
        }
        val action = info?.imeOptions?.and(EditorInfo.IME_MASK_ACTION)
        if ((action != null) &&
            (action != EditorInfo.IME_ACTION_NONE) &&
            (action != EditorInfo.IME_ACTION_UNSPECIFIED)
        ) {
            conn.performEditorAction(action)
        } else {
            conn.commitText("\n", 1)
        }
    }

    private fun getActionLabel(): String {
        val info = currentInputEditorInfo ?: return "⏎"
        if (shouldForceReturnKey(info)) {
            return "⏎"
        }
        return when (info.imeOptions and EditorInfo.IME_MASK_ACTION) {
            EditorInfo.IME_ACTION_SEARCH -> "search"
            EditorInfo.IME_ACTION_SEND -> "send"
            EditorInfo.IME_ACTION_GO -> "go"
            EditorInfo.IME_ACTION_DONE -> "done"
            EditorInfo.IME_ACTION_NEXT -> "next"
            else -> "⏎"
        }
    }

    private fun triggerFeedback(view: View) {
        view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        audioManager?.playSoundEffect(AudioManager.FX_KEYPRESS_STANDARD)
    }

    private fun createKeyBackground(
        isFunctionKey: Boolean,
        isHighlighted: Boolean
    ): Drawable {
        val baseColor = when {
            isHighlighted -> brightestKeyColor()
            customKeyColor() != null && isFunctionKey -> functionKeyColor()
            customKeyColor() != null -> customKeyColor()!!
            isFunctionKey && isNightMode() -> Color.rgb(69, 72, 82)
            isFunctionKey -> Color.rgb(194, 199, 208)
            isNightMode() -> Color.rgb(49, 51, 59)
            else -> Color.WHITE
        }

        val shape = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(6).toFloat()
            setColor(baseColor)
        }

        val rippleColor = ColorStateList.valueOf(Color.argb(50, 0, 0, 0))
        val ripple = RippleDrawable(rippleColor, shape, shape)
        val pad = dp(3)
        return InsetDrawable(ripple, pad, pad, pad, pad)
    }

    private fun rowLayoutParams() = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT,
        ViewGroup.LayoutParams.WRAP_CONTENT
    )

    private fun isNightMode(): Boolean =
        (resources.configuration.uiMode and android.content.res.Configuration.UI_MODE_NIGHT_MASK) ==
            android.content.res.Configuration.UI_MODE_NIGHT_YES

    private fun keyboardSurfaceColor(): Int =
        customKeyColor()?.let(::darkerColor)
            ?: if (isNightMode()) Color.rgb(31, 33, 40) else Color.rgb(218, 222, 229)

    private fun customKeyColor(): Int? =
        themePreferences.getInt(KeyboardThemePreferences.KEY_COLOR, 0).takeIf { it != 0 }

    private fun darkerColor(color: Int): Int {
        val hsv = FloatArray(3)
        Color.colorToHSV(color, hsv)
        hsv[2] = (hsv[2] * 0.32f).coerceAtMost(0.32f)
        return Color.HSVToColor(hsv)
    }

    private fun brightestKeyColor(): Int {
        val color = customKeyColor()
            ?: return phoneThemeHighlightColor()
        val hsv = FloatArray(3)
        Color.colorToHSV(color, hsv)
        hsv[2] = (hsv[2] + 1f) / 2f
        return Color.HSVToColor(hsv)
    }

    private fun phoneThemeHighlightColor(): Int {
        val value = TypedValue()
        if (theme.resolveAttribute(android.R.attr.colorAccent, value, true)) {
            return if (value.resourceId != 0) getColor(value.resourceId) else value.data
        }
        return Color.rgb(24, 118, 242)
    }

    private fun functionKeyColor(): Int {
        val keyHsv = FloatArray(3)
        Color.colorToHSV(customKeyColor() ?: return keyTextColor(), keyHsv)
        val surfaceHsv = FloatArray(3)
        Color.colorToHSV(keyboardSurfaceColor(), surfaceHsv)
        keyHsv[2] = (keyHsv[2] + surfaceHsv[2]) / 2f
        return Color.HSVToColor(keyHsv)
    }

    private fun readableTextColor(backgroundColor: Int): Int {
        val brightness = (Color.red(backgroundColor) * 299 +
            Color.green(backgroundColor) * 587 +
            Color.blue(backgroundColor) * 114) / 1000
        return if (brightness >= 150) Color.rgb(30, 32, 37) else Color.WHITE
    }

    private fun isLightColor(color: Int): Boolean =
        (Color.red(color) * 299 + Color.green(color) * 587 + Color.blue(color) * 114) / 1000 >= 150

    private fun keyTextColor(): Int =
        if (isNightMode()) Color.rgb(245, 245, 250) else Color.rgb(30, 32, 37)

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        backspaceRunnable?.let { repeatHandler.removeCallbacks(it) }
        voiceTypingController?.release()
        voiceTypingController = null
        colorUpdateRunnable?.let { repeatHandler.removeCallbacks(it) }
        themePreferences.unregisterOnSharedPreferenceChangeListener(themePreferenceListener)
        super.onDestroy()
    }
}
