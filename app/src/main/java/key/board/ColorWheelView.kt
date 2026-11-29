package key.board

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.atan2
import kotlin.math.min
import kotlin.math.sqrt
import java.util.concurrent.Executors

class ColorWheelView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var selectedColor: Int = Color.RED
        set(value) {
            field = value
            if (wheelRadius > 0f) updateSelectorFromColor()
            invalidate()
        }

    var onColorSelected: ((Int) -> Unit)? = null

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private companion object {
        const val WHEEL_BITMAP_SIZE = 360
        private val bitmapLock = Any()
        private val bitmapExecutor = Executors.newSingleThreadExecutor()
        @Volatile private var cachedWheelBitmap: Bitmap? = null
    }
    private var wheelBitmap: Bitmap? = null
    private var isLoadingWheelBitmap = false
    private var wheelRect = RectF()
    private var wheelRadius = 0f
    private var selectorX = 0f
    private var selectorY = 0f

    init {
        isClickable = true
        contentDescription = context.getString(R.string.color_wheel_description)
    }

    override fun onSizeChanged(width: Int, height: Int, oldWidth: Int, oldHeight: Int) {
        super.onSizeChanged(width, height, oldWidth, oldHeight)
        val diameter = min(width, height).coerceAtLeast(1)
        wheelRadius = (diameter / 2f) * 0.88f
        val centerX = width / 2f
        val centerY = height / 2f
        wheelRect = RectF(
            centerX - diameter / 2f,
            centerY - diameter / 2f,
            centerX + diameter / 2f,
            centerY + diameter / 2f
        )
        wheelBitmap = cachedWheelBitmap
        updateSelectorFromColor()
        if (wheelBitmap == null && !isLoadingWheelBitmap) {
            isLoadingWheelBitmap = true
            bitmapExecutor.execute {
                val bitmap = synchronized(bitmapLock) {
                    cachedWheelBitmap ?: createWheelBitmap().also { cachedWheelBitmap = it }
                }
                post {
                    wheelBitmap = bitmap
                    updateSelectorFromColor()
                    invalidate()
                }
            }
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val bitmap = wheelBitmap
        if (bitmap == null) {
            paint.style = Paint.Style.FILL
            paint.color = Color.LTGRAY
            canvas.drawCircle(width / 2f, height / 2f, wheelRadius, paint)
            return
        }
        canvas.drawBitmap(bitmap, null, wheelRect, paint)
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 3.dp
        paint.color = Color.WHITE
        canvas.drawCircle(selectorX, selectorY, 10.dp, paint)
        paint.strokeWidth = 1.5.dp
        paint.color = Color.BLACK
        canvas.drawCircle(selectorX, selectorY, 12.dp, paint)
        paint.style = Paint.Style.FILL
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                updateColorAt(event.x, event.y)
                return true
            }
            MotionEvent.ACTION_UP -> {
                updateColorAt(event.x, event.y)
                performClick()
                return true
            }
            MotionEvent.ACTION_CANCEL -> return true
        }
        return false
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    private fun updateColorAt(x: Float, y: Float) {
        val centerX = width / 2f
        val centerY = height / 2f
        val dx = x - centerX
        val dy = y - centerY
        val distance = sqrt(dx * dx + dy * dy)
        if (distance > wheelRadius) return
        selectorX = centerX + dx
        selectorY = centerY + dy

        val hue = ((Math.toDegrees(atan2(dy, dx).toDouble()).toFloat() + 360f) % 360f)
        val saturation = (distance / wheelRadius).coerceIn(0f, 1f)
        val currentHsv = FloatArray(3)
        Color.colorToHSV(selectedColor, currentHsv)
        selectedColor = Color.HSVToColor(floatArrayOf(hue, saturation, currentHsv[2]))
        onColorSelected?.invoke(selectedColor)
    }

    private fun updateSelectorFromColor() {
        val hsv = FloatArray(3)
        Color.colorToHSV(selectedColor, hsv)
        val angle = Math.toRadians(hsv[0].toDouble())
        val distance = hsv[1] * wheelRadius
        selectorX = width / 2f + (kotlin.math.cos(angle) * distance).toFloat()
        selectorY = height / 2f + (kotlin.math.sin(angle) * distance).toFloat()
    }

    private fun createWheelBitmap(): Bitmap {
        val diameter = WHEEL_BITMAP_SIZE
        val bitmap = Bitmap.createBitmap(diameter, diameter, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(diameter * diameter)
        val center = (diameter - 1) / 2f
        val radius = center * 0.88f
        val hsv = floatArrayOf(0f, 0f, 1f)
        for (y in 0 until diameter) {
            for (x in 0 until diameter) {
                val dx = x - center
                val dy = y - center
                val distance = sqrt(dx * dx + dy * dy)
                if (distance <= radius) {
                    hsv[0] = ((Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat() + 360f) % 360f)
                    hsv[1] = (distance / radius).coerceIn(0f, 1f)
                    pixels[y * diameter + x] = Color.HSVToColor(hsv)
                } else {
                    pixels[y * diameter + x] = Color.TRANSPARENT
                }
            }
        }
        bitmap.setPixels(pixels, 0, diameter, 0, 0, diameter, diameter)
        return bitmap
    }

    private val Number.dp: Float
        get() = toFloat() * resources.displayMetrics.density
}

object KeyboardThemePreferences {
    const val FILE_NAME = "keyboard_theme"
    const val KEY_COLOR = "letter_color"
    const val KEY_ABC_COLOR = "abc_key_color"
    const val KEY_COLOR_TARGET = "color_wheel_target"
    const val COLOR_TARGET_BASE = 0
    const val COLOR_TARGET_ABC = 1
    const val KEY_HEIGHT_DP = "keyboard_key_height_dp"
    const val DEFAULT_KEY_HEIGHT_DP = 46
    const val MIN_KEY_HEIGHT_DP = 36
    const val MAX_KEY_HEIGHT_DP = 72
}
