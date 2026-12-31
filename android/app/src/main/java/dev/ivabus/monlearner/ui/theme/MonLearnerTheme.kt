package dev.ivabus.monlearner.ui.theme

import android.app.Activity
import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import dev.ivabus.monlearner.core.model.ThemeMode

private val MonLightColors = lightColorScheme(
    primary = Color(0xFF155CE0),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD8E4FF),
    onPrimaryContainer = Color(0xFF001B4D),
    secondary = Color(0xFF4F5D80),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFDCE3F8),
    onSecondaryContainer = Color(0xFF0E1B37),
    tertiary = Color(0xFF6B4EA0),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFEBDDFE),
    onTertiaryContainer = Color(0xFF240958),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFFAF9FD),
    onBackground = Color(0xFF1A1B20),
    surface = Color(0xFFFAF9FD),
    onSurface = Color(0xFF1A1B20),
    surfaceVariant = Color(0xFFE2E2EC),
    onSurfaceVariant = Color(0xFF44464F),
    outline = Color(0xFF757680),
    outlineVariant = Color(0xFFC5C6D0),
)

private val MonDarkColors = darkColorScheme(
    primary = Color(0xFFADC6FF),
    onPrimary = Color(0xFF002D73),
    primaryContainer = Color(0xFF0043A4),
    onPrimaryContainer = Color(0xFFD8E4FF),
    secondary = Color(0xFFBFC6DC),
    onSecondary = Color(0xFF283045),
    secondaryContainer = Color(0xFF3E475D),
    onSecondaryContainer = Color(0xFFDCE3F8),
    tertiary = Color(0xFFD6BBFF),
    onTertiary = Color(0xFF3B1E6E),
    tertiaryContainer = Color(0xFF533686),
    onTertiaryContainer = Color(0xFFEBDDFE),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF121318),
    onBackground = Color(0xFFE3E2E8),
    surface = Color(0xFF121318),
    onSurface = Color(0xFFE3E2E8),
    surfaceVariant = Color(0xFF44464F),
    onSurfaceVariant = Color(0xFFC5C6D0),
    outline = Color(0xFF8F909A),
    outlineVariant = Color(0xFF44464F),
)

@Immutable
data class SemanticColors(
    val positive: Color,
    val warning: Color,
    val negative: Color,
    val info: Color,
    val purple: Color,
    val teal: Color,
)

private val LightSemanticColors = SemanticColors(
    positive = Color(0xFF1B7F37),
    warning = Color(0xFFB45309),
    negative = Color(0xFFC62828),
    info = Color(0xFF1565C0),
    purple = Color(0xFF6D28D9),
    teal = Color(0xFF0F766E),
)

private val DarkSemanticColors = SemanticColors(
    positive = Color(0xFF4ADE80),
    warning = Color(0xFFFBBF24),
    negative = Color(0xFFF87171),
    info = Color(0xFF60A5FA),
    purple = Color(0xFFC084FC),
    teal = Color(0xFF2DD4BF),
)

val LocalSemanticColors = staticCompositionLocalOf { LightSemanticColors }

object ScoreColors {
    @Composable
    fun forScore(score: Double, threshold: Double = 0.0): Color {
        val sem = LocalSemanticColors.current
        return when {
            score >= threshold + 1.5 -> sem.positive
            score >= threshold - 0.5 -> sem.warning
            else -> sem.negative
        }
    }

    @Composable
    fun forCategory(category: String?): Color {
        val sem = LocalSemanticColors.current
        return when (category?.lowercase()) {
            "recommended" -> sem.positive
            "uncertain" -> sem.warning
            "rejected" -> sem.negative
            else -> MaterialTheme.colorScheme.onSurfaceVariant
        }
    }

    @Composable
    fun forRating(rating: String): Color {
        val sem = LocalSemanticColors.current
        return when (rating.lowercase()) {
            "general" -> sem.positive
            "sensitive" -> sem.info
            "questionable" -> sem.warning
            "explicit" -> sem.negative
            else -> MaterialTheme.colorScheme.onSurfaceVariant
        }
    }

    @Composable
    fun forTagCategory(category: String): Color {
        val sem = LocalSemanticColors.current
        return when (category.lowercase()) {
            "artist" -> sem.info
            "character" -> sem.positive
            "copyright" -> sem.purple
            "meta" -> sem.warning
            else -> MaterialTheme.colorScheme.onSurfaceVariant
        }
    }
}

@Composable
fun MonLearnerTheme(
    themeMode: ThemeMode = ThemeMode.SYSTEM,
    dynamicColor: Boolean = true,
    content: @Composable () -> Unit,
) {
    val darkTheme = when (themeMode) {
        ThemeMode.SYSTEM -> isSystemInDarkTheme()
        ThemeMode.LIGHT -> false
        ThemeMode.DARK -> true
    }
    val context = LocalContext.current
    val colorScheme: ColorScheme = when {
        dynamicColor && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> {
            if (darkTheme) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        }
        darkTheme -> MonDarkColors
        else -> MonLightColors
    }
    val semantics = if (darkTheme) DarkSemanticColors else LightSemanticColors
    val view = LocalView.current
    if (!view.isInEditMode) {
        SideEffect {
            val window = (view.context as? Activity)?.window ?: return@SideEffect
            val controller = WindowCompat.getInsetsController(window, view)
            controller.isAppearanceLightStatusBars = !darkTheme
            controller.isAppearanceLightNavigationBars = !darkTheme
        }
    }

    CompositionLocalProvider(LocalSemanticColors provides semantics) {
        MaterialTheme(
            colorScheme = colorScheme,
            typography = Typography(),
            content = content,
        )
    }
}
