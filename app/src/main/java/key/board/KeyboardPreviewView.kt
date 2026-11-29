package key.board

import android.content.Context
import android.content.SharedPreferences
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View

class KeyboardPreviewView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {
    private val preferences =
        context.getSharedPreferences(KeyboardThemePreferences.FILE_NAME, Context.MODE_PRIVATE)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val density = resources.displayMetrics.density
    private val preferenceListener = SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        when (key) {
            KeyboardThemePreferences.KEY_COLOR -> invalidate()
            KeyboardThemePreferences.KEY_HEIGHT_DP -> {
                previewKeyHeightDp = preferences.getInt(
                    KeyboardThemePreferences.KEY_HEIGHT_DP,
                    KeyboardThemePreferences.DEFAULT_KEY_HEIGHT_DP
                )
            }
        }
    }

    var previewKeyHeightDp: Int = preferences.getInt(
        KeyboardThemePreferences.KEY_HEIGHT_DP,
        KeyboardThemePreferences.DEFAULT_KEY_HEIGHT_DP
    ).coerceIn(KeyboardThemePreferences.MIN_KEY_HEIGHT_DP, KeyboardThemePreferences.MAX_KEY_HEIGHT_DP)
        set(value) {
            field = value.coerceIn(
                KeyboardThemePreferences.MIN_KEY_HEIGHT_DP,
                KeyboardThemePreferences.MAX_KEY_HEIGHT_DP
            )
            requestLayout()
            invalidate()
        }

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_YES
        contentDescription = context.getString(R.string.keyboard_preview_description)
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        preferences.registerOnSharedPreferenceChangeListener(preferenceListener)
    }

    override fun onDetachedFromWindow() {
        preferences.unregisterOnSharedPreferenceChangeListener(preferenceListener)
        super.onDetachedFromWindow()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val measuredWidth = resolveSize(suggestedMinimumWidth, widthMeasureSpec)
        val desiredHeight = dp(6 * previewKeyHeightDp + 6)
        val measuredHeight = resolveSize(desiredHeight, heightMeasureSpec)
        setMeasuredDimension(measuredWidth, measuredHeight)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val customColor = preferences.getInt(KeyboardThemePreferences.KEY_COLOR, 0).takeIf { it != 0 }
        val nightMode = (resources.configuration.uiMode and
            android.content.res.Configuration.UI_MODE_NIGHT_MASK) ==
            android.content.res.Configuration.UI_MODE_NIGHT_YES
        val surface = customColor?.let(::darkerColor)
            ?: if (nightMode) Color.rgb(31, 33, 40) else Color.rgb(218, 222, 229)
        val keyColor = customColor ?: if (nightMode) Color.rgb(49, 51, 59) else Color.WHITE
        val functionColor = customColor?.let(::secondaryKeyColor)
            ?: if (nightMode) Color.rgb(69, 72, 82) else Color.rgb(194, 199, 208)
        val highlightColor = customColor?.let(::brightestKeyColor) ?: phoneThemeHighlightColor()

        paint.style = Paint.Style.FILL
        paint.color = surface
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), paint)

        val rowHeight = previewKeyHeightDp * density
        val rootPadding = 3f * density
        var y = rootPadding
        val rows = listOf(
            listOf("⌬" to 1.3f, "" to 7.4f, "∿" to 1.3f),
            "1234567890".map { it.toString() to 1f },
            "qwertyuiop".map { it.toString() to 1f },
            listOf("" to .5f) + "asdfghjkl".map { it.toString() to 1f } + listOf("" to .5f),
            listOf("⇧" to 1.5f) + "zxcvbnm".map { it.toString() to 1f } + listOf("⌫" to 1.5f),
            listOf("?123" to 1.4f, "," to .8f, "space" to 5f, "." to .8f, "⏎" to 2f)
        )

        rows.forEachIndexed { rowIndex, row ->
            drawRow(
                canvas = canvas,
                keys = row,
                top = y,
                height = rowHeight,
                defaultColor = if (rowIndex == 0) functionColor else keyColor,
                functionColor = functionColor,
                highlightColor = highlightColor,
                functionKeys = rowIndex == 4 || rowIndex == 5
            )
            y += rowHeight
        }
    }

    private fun drawRow(
        canvas: Canvas,
        keys: List<Pair<String, Float>>,
        top: Float,
        height: Float,
        defaultColor: Int,
        functionColor: Int,
        highlightColor: Int,
        functionKeys: Boolean
    ) {
        val totalWeight = keys.sumOf { it.second.toDouble() }.toFloat()
        val slotWidth = width / totalWeight
        var x = 0f
        val inset = 3f * density
        keys.forEach { (label, weight) ->
            val keyWidth = slotWidth * weight
            if (label.isNotEmpty()) {
                val highlighted = label == "⏎" || label == "∿"
                val isFunctionKey = functionKeys &&
                    (label !in "abcdefghijklmnopqrstuvwxyz" && label != "space")
                val fill = when {
                    highlighted -> highlightColor
                    isFunctionKey -> functionColor
                    else -> defaultColor
                }
                paint.color = fill
                canvas.drawRoundRect(
                    RectF(
                        x + inset,
                        top + inset,
                        x + keyWidth - inset,
                        top + height - inset
                    ),
                    5f * density,
                    5f * density,
                    paint
                )
                paint.color = readableTextColor(fill)
                paint.textAlign = Paint.Align.CENTER
                paint.textSize = when {
                    label == "space" -> 13f * density
                    label.length > 2 -> 13f * density
                    else -> 18f * density
                }
                paint.typeface = if (isFunctionKey || highlighted) {
                    android.graphics.Typeface.DEFAULT_BOLD
                } else {
                    android.graphics.Typeface.DEFAULT
                }
                val baseline = top + height / 2f - (paint.ascent() + paint.descent()) / 2f
                canvas.drawText(label, x + keyWidth / 2f, baseline, paint)
            }
            x += keyWidth
        }
    }

    private fun readableTextColor(backgroundColor: Int): Int {
        val brightness = (Color.red(backgroundColor) * 299 +
            Color.green(backgroundColor) * 587 + Color.blue(backgroundColor) * 114) / 1000
        return if (brightness >= 150) Color.rgb(30, 32, 37) else Color.WHITE
    }

    private fun brightestKeyColor(color: Int): Int {
        val hsv = FloatArray(3)
        Color.colorToHSV(color, hsv)
        hsv[2] = (hsv[2] + 1f) / 2f
        return Color.HSVToColor(hsv)
    }

    private fun phoneThemeHighlightColor(): Int {
        val value = TypedValue()
        if (context.theme.resolveAttribute(android.R.attr.colorAccent, value, true)) {
            return if (value.resourceId != 0) context.getColor(value.resourceId) else value.data
        }
        return Color.rgb(24, 118, 242)
    }

    private fun secondaryKeyColor(color: Int): Int {
        val keyHsv = FloatArray(3)
        Color.colorToHSV(color, keyHsv)
        val surfaceHsv = FloatArray(3)
        Color.colorToHSV(darkerColor(color), surfaceHsv)
        keyHsv[2] = (keyHsv[2] + surfaceHsv[2]) / 2f
        return Color.HSVToColor(keyHsv)
    }

    private fun dp(value: Int): Int = (value * density).toInt()

    private fun darkerColor(color: Int): Int {
        val hsv = FloatArray(3)
        Color.colorToHSV(color, hsv)
        hsv[2] = (hsv[2] * 0.32f).coerceAtMost(0.32f)
        return Color.HSVToColor(hsv)
    }
}
