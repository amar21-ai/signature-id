package com.dsai.sigver.ui

import android.graphics.Bitmap
import android.text.format.DateUtils
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.People
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.People
import androidx.compose.material.icons.rounded.QuestionMark
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.dsai.sigver.data.Event
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

// ================================================================ page frame

/**
 * Page: small app bar (back + title) or a large headline (tab pages), scrolling content,
 * optional pinned bottom bar and bottom navigation.
 */
@Composable
fun AppPage(
    title: String,
    onBack: (() -> Unit)?,
    subtitle: String? = null,
    leading: (@Composable () -> Unit)? = null,
    actions: @Composable RowScope.() -> Unit = {},
    bottomBar: (@Composable () -> Unit)? = null,
    navBar: (@Composable () -> Unit)? = null,
    large: Boolean = false,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(color = MaterialTheme.colorScheme.surface, modifier = Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize()) {
            Column(Modifier.weight(1f).statusBarsPadding()) {
                Row(Modifier.fillMaxWidth().height(64.dp).padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                    if (onBack != null) IconButton(onBack) { Icon(Icons.AutoMirrored.Rounded.ArrowBack, "Back") }
                    else Spacer(Modifier.width(12.dp))
                    if (!large) Text(title, style = MaterialTheme.typography.titleLarge, maxLines = 1, overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f).padding(start = 4.dp))
                    else Spacer(Modifier.weight(1f))
                    actions()
                }
                Column(
                    Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (large || subtitle != null || leading != null) Row(
                        Modifier.padding(start = 4.dp, bottom = 8.dp), verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (leading != null) { leading(); Spacer(Modifier.width(14.dp)) }
                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            if (large) Text(title, style = MaterialTheme.typography.headlineLarge)
                            if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                    content()
                    Spacer(Modifier.height(20.dp))
                }
            }
            if (bottomBar != null) Box(
                Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surface)
                    .then(if (navBar == null) Modifier.navigationBarsPadding() else Modifier)
                    .padding(horizontal = 16.dp, vertical = 12.dp),
            ) { bottomBar() }
            navBar?.invoke()
        }
    }
}

enum class Tab { Home, Clients, Activity }

@Composable
fun BottomNav(current: Tab, onSelect: (Tab) -> Unit) {
    NavigationBar(containerColor = MaterialTheme.colorScheme.surfaceContainer) {
        for (t in Tab.entries) {
            val on = t == current
            NavigationBarItem(
                selected = on, onClick = { if (!on) onSelect(t) },
                icon = {
                    Icon(when (t) {
                        Tab.Home -> if (on) Icons.Rounded.Home else Icons.Outlined.Home
                        Tab.Clients -> if (on) Icons.Rounded.People else Icons.Outlined.People
                        Tab.Activity -> if (on) Icons.Rounded.History else Icons.Outlined.History
                    }, null)
                },
                label = { Text(t.name, style = MaterialTheme.typography.labelMedium) },
                colors = NavigationBarItemDefaults.colors(indicatorColor = MaterialTheme.colorScheme.secondaryContainer),
            )
        }
    }
}

/** Section title with an optional action on the right. */
@Composable
fun SectionTitle(text: String, modifier: Modifier = Modifier, trailing: (@Composable () -> Unit)? = null) {
    Row(modifier.fillMaxWidth().padding(start = 4.dp, top = 14.dp).height(40.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(text, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
        trailing?.invoke()
    }
}

/** Rounded tonal container. */
@Composable
fun Panel(
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null,
    color: Color = MaterialTheme.colorScheme.surfaceContainerLow,
    padding: PaddingValues = PaddingValues(18.dp),
    shape: RoundedCornerShape = RoundedCornerShape(28.dp),
    content: @Composable ColumnScope.() -> Unit,
) {
    Column(
        modifier.fillMaxWidth().clip(shape).background(color)
            .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier).padding(padding),
        content = content,
    )
}

// ================================================================ expressive lists

/** List items share tight gaps; only the first and last get the big corners. */
@Composable
fun ExpressiveList(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(3.dp), content = content)
}

fun itemShape(index: Int, count: Int): RoundedCornerShape {
    val big = 22.dp; val small = 6.dp
    val top = if (index == 0) big else small; val bottom = if (index == count - 1) big else small
    return RoundedCornerShape(topStart = top, topEnd = top, bottomStart = bottom, bottomEnd = bottom)
}

@Composable
fun ListItemX(
    index: Int, count: Int, title: String, subtitle: String? = null,
    lead: (@Composable () -> Unit)? = null, trailing: (@Composable () -> Unit)? = null, onClick: (() -> Unit)? = null,
) {
    Row(
        Modifier.fillMaxWidth().clip(itemShape(index, count)).background(MaterialTheme.colorScheme.surfaceContainerLow)
            .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
            .heightIn(min = 68.dp).padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (lead != null) { lead(); Spacer(Modifier.width(14.dp)) }
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
        if (trailing != null) { Spacer(Modifier.width(10.dp)); trailing() }
    }
}

/** Label left, value right, as a list item. */
@Composable
fun InfoItem(index: Int, count: Int, label: String, value: String) {
    Row(
        Modifier.fillMaxWidth().clip(itemShape(index, count)).background(MaterialTheme.colorScheme.surfaceContainerLow)
            .padding(horizontal = 18.dp, vertical = 15.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
        Text(value, style = MaterialTheme.typography.bodyLarge.merge(Numeric), color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

// ================================================================ buttons

@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true,
                  icon: ImageVector? = null, busy: Boolean = false) {
    Button(onClick, modifier.height(56.dp), enabled = enabled && !busy, shape = CircleShape, contentPadding = PaddingValues(horizontal = 24.dp)) {
        if (busy) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.5.dp, color = MaterialTheme.colorScheme.onPrimary)
        else {
            if (icon != null) { Icon(icon, null, Modifier.size(22.dp)); Spacer(Modifier.width(8.dp)) }
            Text(text, style = MaterialTheme.typography.labelLarge)
        }
    }
}

@Composable
fun SecondaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, icon: ImageVector? = null) {
    FilledTonalButton(onClick, modifier.height(56.dp), enabled = enabled, shape = CircleShape, contentPadding = PaddingValues(horizontal = 22.dp)) {
        if (icon != null) { Icon(icon, null, Modifier.size(22.dp)); Spacer(Modifier.width(8.dp)) }
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
fun OutlineButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
    OutlinedButton(onClick, modifier.height(56.dp), enabled = enabled, shape = CircleShape,
        border = BorderStroke(1.5.dp, MaterialTheme.colorScheme.outlineVariant), contentPadding = PaddingValues(horizontal = 22.dp),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.onSurface)) {
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

// ================================================================ signatures

/** Signature tile: light in both themes, ink drawn dark. Stored ink images are white strokes on black. */
@Composable
fun SigTile(bitmap: Bitmap?, modifier: Modifier = Modifier, caption: String? = null, height: Dp = 116.dp,
            placeholder: String = "No signature", busy: Boolean = false, shape: RoundedCornerShape = RoundedCornerShape(24.dp)) {
    val p = AppTheme.palette
    Column(modifier.height(height).clip(shape).background(p.tile).padding(start = 12.dp, end = 12.dp, top = 10.dp, bottom = 12.dp)) {
        if (caption != null) Text(caption, style = MaterialTheme.typography.labelMedium, color = p.tileLabel)
        Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
            when {
                busy -> CircularProgressIndicator(Modifier.size(26.dp), strokeWidth = 2.5.dp, color = Color(0xFF006B5F))
                bitmap != null -> Image(bitmap.asImageBitmap(), caption, contentScale = ContentScale.Fit,
                    colorFilter = inkFilter(p.tile, Color(0xFF16201D)), modifier = Modifier.fillMaxSize().padding(top = 6.dp))
                else -> Text(placeholder, style = MaterialTheme.typography.bodySmall, color = p.tileLabel, textAlign = TextAlign.Center)
            }
        }
    }
}

/** grey level v -> paper + v * (ink - paper) */
fun inkFilter(paper: Color, ink: Color): ColorFilter = ColorFilter.colorMatrix(ColorMatrix(floatArrayOf(
    ink.red - paper.red, 0f, 0f, 0f, paper.red * 255f,
    ink.green - paper.green, 0f, 0f, 0f, paper.green * 255f,
    ink.blue - paper.blue, 0f, 0f, 0f, paper.blue * 255f,
    0f, 0f, 0f, 0f, 255f,
)))

// ================================================================ verdict

enum class Verdict { Match, NoMatch, Unknown }

/** Scalloped "cookie" seal (Material Expressive's verified shape) with the verdict symbol. Same shape as the logo. */
@Composable
fun VerdictSeal(verdict: Verdict, size: Dp = 96.dp) {
    val p = AppTheme.palette
    val (bg, fg, icon) = when (verdict) {
        Verdict.Match -> Triple(p.okContainer, p.onOkContainer, Icons.Rounded.Check)
        Verdict.NoMatch -> Triple(p.badContainer, p.onBadContainer, Icons.Rounded.Close)
        Verdict.Unknown -> Triple(p.unknownContainer, p.onUnknownContainer, Icons.Rounded.QuestionMark)
    }
    Box(Modifier.size(size), contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) { drawPath(cookiePath(this.size.minDimension), bg) }
        Icon(icon, null, tint = fg, modifier = Modifier.size(size * 0.48f))
    }
}

fun cookiePath(side: Float, bumps: Int = 9, depth: Float = 0.035f): Path {
    val c = side / 2f; val r = side * (0.5f - depth); val a = side * depth
    return Path().apply {
        for (i in 0..360) {
            val t = i * PI / 180.0
            val rr = r + a * cos(bumps * t)
            val x = (c + rr * cos(t)).toFloat(); val y = (c + rr * sin(t)).toFloat()
            if (i == 0) moveTo(x, y) else lineTo(x, y)
        }
        close()
    }
}

/** Wavy progress (Material Expressive): wavy fill up to the score, flat track after it, a tick at the threshold. */
@Composable
fun WavyMeter(score: Float, threshold: Float, accepted: Boolean, modifier: Modifier = Modifier, compact: Boolean = false) {
    val p = AppTheme.palette
    val fill = if (accepted) p.ok else p.bad
    val track = MaterialTheme.colorScheme.outlineVariant
    val tick = MaterialTheme.colorScheme.onSurface
    Canvas(modifier.fillMaxWidth().height(if (compact) 14.dp else 24.dp)) {
        val stroke = (if (compact) 3.5.dp else 5.dp).toPx()
        val amp = (if (compact) 2.5.dp else 4.dp).toPx()
        val wave = (if (compact) 5.dp else 7.dp).toPx()
        val cy = size.height / 2f
        val x0 = stroke / 2f; val x1 = size.width - stroke / 2f
        val end = x0 + (x1 - x0) * score.coerceIn(0f, 1f)
        val path = Path()
        var x = x0
        path.moveTo(x, cy)
        while (x < end) { x = minOf(end, x + 2f); path.lineTo(x, cy + amp * sin(x / wave)) }
        drawPath(path, fill, style = Stroke(stroke, cap = StrokeCap.Round))
        val gap = stroke * 2f
        if (end + gap < x1) drawLine(track, Offset(end + gap, cy), Offset(x1, cy), stroke, StrokeCap.Round)
        val tx = x0 + (x1 - x0) * threshold.coerceIn(0f, 1f)
        drawRoundRect(tick, Offset(tx - 2.dp.toPx(), 0f), Size(4.dp.toPx(), size.height), CornerRadius(2.dp.toPx()))
    }
}

/** Score card: label, big number, wavy meter, notes. */
@Composable
fun ScoreCard(score: Float, threshold: Float, accepted: Boolean, footRight: String) {
    val p = AppTheme.palette
    Panel {
        Row(verticalAlignment = Alignment.Bottom) {
            Text("Similarity", style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f).padding(bottom = 6.dp))
            Text(fmt2(score), style = MaterialTheme.typography.displaySmall.merge(Numeric), color = if (accepted) p.ok else p.bad)
        }
        Spacer(Modifier.height(10.dp))
        WavyMeter(score, threshold, accepted)
        Spacer(Modifier.height(8.dp))
        Row {
            Text("Needs ${fmt2(threshold)}", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.weight(1f))
            Text(footRight, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

// ================================================================ people + activity

/** Initials in a tonal circle; the container colour is picked from the name. */
@Composable
fun Avatar(name: String, size: Dp = 44.dp) {
    val cs = MaterialTheme.colorScheme
    val tones = listOf(cs.tertiaryContainer to cs.onTertiaryContainer, cs.primaryContainer to cs.onPrimaryContainer,
        cs.secondaryContainer to cs.onSecondaryContainer)
    val (bg, fg) = tones[abs(name.trim().lowercase().hashCode()) % tones.size]
    val initials = name.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }.take(2).joinToString("") { it.take(1) }.uppercase()
    Box(Modifier.size(size).clip(CircleShape).background(bg), contentAlignment = Alignment.Center) {
        Text(initials.ifEmpty { "?" }, color = fg, style = MaterialTheme.typography.labelLarge)
    }
}

/** Round status lead for activity rows. */
@Composable
fun StatusLead(e: Event) {
    val p = AppTheme.palette
    val (bg, fg, icon) = when {
        e.accepted -> Triple(p.okContainer, p.onOkContainer, Icons.Rounded.Check)
        e.kind == "identify" -> Triple(p.unknownContainer, p.onUnknownContainer, Icons.Rounded.QuestionMark)
        else -> Triple(p.badContainer, p.onBadContainer, Icons.Rounded.Close)
    }
    Box(Modifier.size(44.dp).clip(CircleShape).background(bg), contentAlignment = Alignment.Center) {
        Icon(icon, null, tint = fg, modifier = Modifier.size(22.dp))
    }
}

fun eventSubtitle(e: Event): String {
    val what = when {
        e.kind == "verify" && e.accepted -> "Matched"
        e.kind == "verify" -> "Didn't match"
        e.accepted -> "Identified"
        else -> "No client matched"
    }
    return "$what · ${ago(e.time)}"
}

@Composable
fun EmptyState(icon: ImageVector, title: String, body: String, modifier: Modifier = Modifier) {
    Column(modifier.fillMaxWidth().padding(vertical = 28.dp, horizontal = 16.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Box(Modifier.size(64.dp).clip(CircleShape).background(MaterialTheme.colorScheme.secondaryContainer), contentAlignment = Alignment.Center) {
            Icon(icon, null, tint = MaterialTheme.colorScheme.onSecondaryContainer, modifier = Modifier.size(30.dp))
        }
        Text(title, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
        Text(body, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
    }
}

/** Tip / explanation with an icon. */
@Composable
fun Note(icon: ImageVector, text: String, tone: Color = MaterialTheme.colorScheme.primary) {
    Row(verticalAlignment = Alignment.Top) {
        Icon(icon, null, tint = tone, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(12.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

fun ago(t: Long): String {
    val now = System.currentTimeMillis()
    return if (now - t < 60_000) "just now" else DateUtils.getRelativeTimeSpanString(t, now, DateUtils.MINUTE_IN_MILLIS).toString()
}

fun fmt2(x: Float): String = String.format(Locale.US, "%.2f", x)
fun pct(p: Float): String = String.format(Locale.US, "%.0f", p * 100) + "%"
