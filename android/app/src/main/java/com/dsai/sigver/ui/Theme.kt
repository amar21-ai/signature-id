package com.dsai.sigver.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.dsai.sigver.R

/*
 * Material 3 Expressive look: tonal palette from one teal seed, Figtree type,
 * large rounded containers, verdict colours as tonal containers.
 */

val Figtree = FontFamily(
    Font(R.font.figtree_regular, FontWeight.Normal),
    Font(R.font.figtree_medium, FontWeight.Medium),
    Font(R.font.figtree_semibold, FontWeight.SemiBold),
    Font(R.font.figtree_bold, FontWeight.Bold),
    Font(R.font.figtree_extrabold, FontWeight.ExtraBold),
)

/** Colours Material's scheme has no slot for: verdict containers and the signature tile. */
@Immutable
data class Palette(
    val ok: Color, val okContainer: Color, val onOkContainer: Color,
    val bad: Color, val badContainer: Color, val onBadContainer: Color,
    val unknown: Color, val unknownContainer: Color, val onUnknownContainer: Color,
    val tile: Color,        // signature tiles stay light in both themes so the ink is readable
    val tileLabel: Color,
)

private val LightPalette = Palette(
    ok = Color(0xFF1B6C33), okContainer = Color(0xFFB6F2BE), onOkContainer = Color(0xFF00210A),
    bad = Color(0xFFBA1A1A), badContainer = Color(0xFFFFDAD6), onBadContainer = Color(0xFF410002),
    unknown = Color(0xFF7A5900), unknownContainer = Color(0xFFFFDF9E), onUnknownContainer = Color(0xFF261A00),
    tile = Color(0xFFE2E9E6), tileLabel = Color(0xFF3F4946),
)

private val DarkPalette = Palette(
    ok = Color(0xFF9BD5A3), okContainer = Color(0xFF00522A), onOkContainer = Color(0xFFB6F2BE),
    bad = Color(0xFFFFB4AB), badContainer = Color(0xFF93000A), onBadContainer = Color(0xFFFFDAD6),
    unknown = Color(0xFFF2C14E), unknownContainer = Color(0xFF5C4300), onUnknownContainer = Color(0xFFFFDF9E),
    tile = Color(0xFFE6ECE9), tileLabel = Color(0xFF3F4946),
)

private val LightScheme: ColorScheme = lightColorScheme(
    primary = Color(0xFF006B5F), onPrimary = Color.White,
    primaryContainer = Color(0xFF9FF2E2), onPrimaryContainer = Color(0xFF00201C),
    secondary = Color(0xFF4A635E), onSecondary = Color.White,
    secondaryContainer = Color(0xFFCCE8E2), onSecondaryContainer = Color(0xFF05201C),
    tertiary = Color(0xFF456179), onTertiary = Color.White,
    tertiaryContainer = Color(0xFFCFE5FF), onTertiaryContainer = Color(0xFF001D33),
    background = Color(0xFFF4FAF8), onBackground = Color(0xFF161D1B),
    surface = Color(0xFFF4FAF8), onSurface = Color(0xFF161D1B),
    surfaceVariant = Color(0xFFDAE5E1), onSurfaceVariant = Color(0xFF3F4946),
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color(0xFFEEF4F2),
    surfaceContainer = Color(0xFFE8EFEC), surfaceContainerHigh = Color(0xFFE2E9E6), surfaceContainerHighest = Color(0xFFDCE4E1),
    outline = Color(0xFF6F7976), outlineVariant = Color(0xFFBFC9C5),
    error = Color(0xFFBA1A1A), onError = Color.White, errorContainer = Color(0xFFFFDAD6), onErrorContainer = Color(0xFF410002),
)

private val DarkScheme: ColorScheme = darkColorScheme(
    primary = Color(0xFF83D5C6), onPrimary = Color(0xFF003731),
    primaryContainer = Color(0xFF005047), onPrimaryContainer = Color(0xFF9FF2E2),
    secondary = Color(0xFFB1CCC6), onSecondary = Color(0xFF1C3531),
    secondaryContainer = Color(0xFF334B47), onSecondaryContainer = Color(0xFFCCE8E2),
    tertiary = Color(0xFFADCAE6), onTertiary = Color(0xFF153349),
    tertiaryContainer = Color(0xFF2C4A63), onTertiaryContainer = Color(0xFFCFE5FF),
    background = Color(0xFF0E1513), onBackground = Color(0xFFDDE4E1),
    surface = Color(0xFF0E1513), onSurface = Color(0xFFDDE4E1),
    surfaceVariant = Color(0xFF3F4946), onSurfaceVariant = Color(0xFFBEC9C5),
    surfaceContainerLowest = Color(0xFF090F0E), surfaceContainerLow = Color(0xFF161D1B),
    surfaceContainer = Color(0xFF1A211F), surfaceContainerHigh = Color(0xFF252B29), surfaceContainerHighest = Color(0xFF2F3634),
    outline = Color(0xFF899390), outlineVariant = Color(0xFF3F4946),
    error = Color(0xFFFFB4AB), onError = Color(0xFF690005), errorContainer = Color(0xFF93000A), onErrorContainer = Color(0xFFFFDAD6),
)

private fun style(size: Int, weight: FontWeight, line: Int, tracking: Double = 0.0) = TextStyle(
    fontFamily = Figtree, fontWeight = weight, fontSize = size.sp, lineHeight = line.sp, letterSpacing = tracking.sp,
)

private val AppTypography = Typography(
    displaySmall = style(36, FontWeight.ExtraBold, 42, -0.6),
    headlineLarge = style(32, FontWeight.Bold, 38, -0.4),
    headlineMedium = style(28, FontWeight.ExtraBold, 34, -0.4),
    headlineSmall = style(24, FontWeight.ExtraBold, 30, -0.3),
    titleLarge = style(20, FontWeight.Bold, 26),
    titleMedium = style(17, FontWeight.Bold, 23),
    titleSmall = style(15, FontWeight.SemiBold, 20),
    bodyLarge = style(16, FontWeight.Normal, 23),
    bodyMedium = style(15, FontWeight.Normal, 21),
    bodySmall = style(13, FontWeight.Normal, 18),
    labelLarge = style(16, FontWeight.Bold, 20),
    labelMedium = style(13, FontWeight.SemiBold, 17),
    labelSmall = style(12, FontWeight.SemiBold, 16),
)

private val AppShapes = Shapes(
    extraSmall = RoundedCornerShape(6.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(20.dp),
    large = RoundedCornerShape(28.dp),
    extraLarge = RoundedCornerShape(32.dp),
)

val Numeric = TextStyle(fontFeatureSettings = "tnum")

val LocalPalette = staticCompositionLocalOf { LightPalette }

object AppTheme {
    val palette: Palette @Composable get() = LocalPalette.current
}

@Composable
fun SignatureTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalPalette provides if (dark) DarkPalette else LightPalette) {
        MaterialTheme(colorScheme = if (dark) DarkScheme else LightScheme, typography = AppTypography, shapes = AppShapes, content = content)
    }
}
