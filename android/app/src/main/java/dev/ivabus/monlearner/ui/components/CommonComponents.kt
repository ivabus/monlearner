package dev.ivabus.monlearner.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.BrokenImage
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Error
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import coil3.compose.SubcomposeAsyncImage
import coil3.request.ImageRequest
import coil3.request.crossfade
import dev.ivabus.monlearner.core.model.ToastMessage
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import java.util.Locale
import kotlin.math.abs

@Composable
fun RemoteImage(
    appState: AppState,
    path: String,
    contentDescription: String?,
    modifier: Modifier = Modifier,
    maxPixelSize: Int? = 720,
    contentScale: ContentScale = ContentScale.Fit,
    placeholderMemoryCacheKey: String? = null,
    instant: Boolean = false,
) {
    val context = LocalContext.current
    val resolvedUrl = remember(path, appState.client, appState.sfwNonce) {
        if (path.isBlank()) "" else appState.client.resolveUrlString(path)
    }
    val loader = appState.imageLoader
    if (resolvedUrl.isEmpty() || loader == null) {
        Box(modifier = modifier, contentAlignment = Alignment.Center) {
            Icon(
                imageVector = Icons.Rounded.BrokenImage,
                contentDescription = contentDescription,
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        return
    }
    val request = remember(resolvedUrl, maxPixelSize, appState.sfwNonce, placeholderMemoryCacheKey, instant) {
        ImageRequest.Builder(context)
            .data(resolvedUrl)
            .memoryCacheKey("${resolvedUrl}#${maxPixelSize ?: 0}#${appState.sfwNonce}")
            .diskCacheKey("${resolvedUrl}#${appState.sfwNonce}")
            .apply {
                if (!placeholderMemoryCacheKey.isNullOrEmpty()) {
                    placeholderMemoryCacheKey(placeholderMemoryCacheKey)
                }
                if (maxPixelSize != null && maxPixelSize > 0) {
                    size(maxPixelSize, maxPixelSize)
                }
                if (!instant) {
                    crossfade(120)
                }
            }
            .build()
    }
    if (instant) {
        AsyncImage(
            model = request,
            imageLoader = loader,
            contentDescription = contentDescription,
            contentScale = contentScale,
            modifier = modifier,
        )
        return
    }
    SubcomposeAsyncImage(
        model = request,
        imageLoader = loader,
        contentDescription = contentDescription,
        contentScale = contentScale,
        modifier = modifier,
        loading = {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                CircularProgressIndicator(
                    modifier = Modifier.size(22.dp),
                    strokeWidth = 2.dp,
                )
            }
        },
        error = {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Icon(
                    imageVector = Icons.Rounded.BrokenImage,
                    contentDescription = contentDescription,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        },
    )
}

private fun Offset.clampToViewport(viewport: IntSize, scale: Float): Offset {
    val maxX = viewport.width * (scale - 1f) / 2f
    val maxY = viewport.height * (scale - 1f) / 2f
    return Offset(x.coerceIn(-maxX, maxX), y.coerceIn(-maxY, maxY))
}

/**
 * Pinch-to-zoom image viewer.
 * When [onSingleTap] is provided and zoom is at rest (scale == 1f), single tap fires immediately
 * with zero double-tap wait (critical for zero-latency Arena voting). Double-tap activates when
 * zoomed in to reset, or when [onSingleTap] is null.
 */
@Composable
fun ZoomableRemoteImage(
    appState: AppState,
    path: String,
    contentDescription: String?,
    modifier: Modifier = Modifier,
    maxPixelSize: Int? = 1600,
    gestureKey: Any = path,
    placeholderMemoryCacheKey: String? = null,
    instant: Boolean = false,
    onSingleTap: (() -> Unit)? = null,
    onHorizontalSwipe: ((Float) -> Unit)? = null,
) {
    var scale by remember(gestureKey) { mutableFloatStateOf(1f) }
    var offset by remember(gestureKey) { mutableStateOf(Offset.Zero) }
    var viewport by remember { mutableStateOf(IntSize.Zero) }

    LaunchedEffect(gestureKey, appState.sfwNonce) {
        scale = 1f
        offset = Offset.Zero
    }

    val gestureModifier = modifier
        .onSizeChanged { size ->
            val previous = viewport
            viewport = size
            offset = if (previous.width > 0 && previous.height > 0) {
                Offset(
                    offset.x * size.width / previous.width,
                    offset.y * size.height / previous.height,
                ).clampToViewport(size, scale)
            } else {
                Offset.Zero
            }
        }
        .pointerInput(gestureKey, onSingleTap) {
            if (onSingleTap != null) {
                // Fast single-tap path: no doubleTap listener when at rest -> 0 ms dispatch!
                detectTapGestures(
                    onTap = {
                        if (scale <= 1.02f) {
                            onSingleTap()
                        } else {
                            scale = 1f
                            offset = Offset.Zero
                        }
                    },
                )
            } else {
                detectTapGestures(
                    onDoubleTap = {
                        if (scale > 1.02f) {
                            scale = 1f
                            offset = Offset.Zero
                        } else {
                            scale = 2.5f
                        }
                    },
                )
            }
        }
        .pointerInput(gestureKey) {
            // Only consume drag/zoom when pinching (2+ pointers) or already zoomed in (>1x).
            // Single-finger drags at 1x pass through cleanly to HorizontalPager / horizontal swipe!
            awaitEachGesture {
                awaitFirstDown(requireUnconsumed = false)
                do {
                    val event = awaitPointerEvent()
                    val pressedCount = event.changes.count { it.pressed }
                    val zoomChange = event.calculateZoom()
                    val isPinching = pressedCount >= 2 || abs(zoomChange - 1f) > 0.005f
                    if (isPinching || scale > 1.02f) {
                        val newScale = (scale * zoomChange).coerceIn(1f, 6f)
                        if (newScale > 1.01f) {
                            val centroid = event.calculateCentroid(useCurrent = false)
                            if (centroid.isSpecified) {
                                // graphicsLayer scales around the center. Keep the touched point under the fingers.
                                val center = Offset(viewport.width / 2f, viewport.height / 2f)
                                val anchor = centroid - center - offset
                                offset = (offset + event.calculatePan() + anchor * (1f - newScale / scale))
                                    .clampToViewport(viewport, newScale)
                                scale = newScale
                            }
                        } else {
                            scale = 1f
                            offset = Offset.Zero
                        }
                        if (isPinching || scale > 1.02f) {
                            event.changes.forEach { change ->
                                if (change.position != change.previousPosition) {
                                    change.consume()
                                }
                            }
                        }
                    }
                } while (event.changes.any { it.pressed })
            }
        }
        .let { base ->
            if (onHorizontalSwipe != null) {
                base.pointerInput(gestureKey, onHorizontalSwipe) {
                    val swipeThreshold = 56.dp.toPx()
                    var totalDrag = 0f
                    detectHorizontalDragGestures(
                        onDragStart = { totalDrag = 0f },
                        onHorizontalDrag = { _, dragAmount ->
                            if (scale <= 1.02f) {
                                totalDrag += dragAmount
                            }
                        },
                        onDragEnd = {
                            if (scale <= 1.02f && abs(totalDrag) >= swipeThreshold) {
                                onHorizontalSwipe(totalDrag)
                            }
                            totalDrag = 0f
                        },
                    )
                }
            } else {
                base
            }
        }

    Box(
        modifier = gestureModifier.clip(RoundedCornerShape(8.dp)),
        contentAlignment = Alignment.Center,
    ) {
        RemoteImage(
            appState = appState,
            path = path,
            contentDescription = contentDescription,
            maxPixelSize = maxPixelSize,
            contentScale = ContentScale.Fit,
            placeholderMemoryCacheKey = placeholderMemoryCacheKey,
            instant = instant,
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer {
                    scaleX = scale
                    scaleY = scale
                    translationX = offset.x
                    translationY = offset.y
                },
        )
    }
}

@Composable
fun MetricPill(
    text: String,
    modifier: Modifier = Modifier,
    tint: Color = MaterialTheme.colorScheme.onSurfaceVariant,
    monospaced: Boolean = true,
) {
    Surface(
        modifier = modifier,
        color = tint.copy(alpha = 0.14f),
        shape = RoundedCornerShape(10.dp),
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall.copy(
                fontFamily = if (monospaced) FontFamily.Monospace else FontFamily.Default,
                fontWeight = FontWeight.Medium,
            ),
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
        )
    }
}

enum class ScoreScaleMode {
    SIGNED,
    PROBABILITY,
    ;

    fun format(value: Double, isDeviation: Boolean = false): String = when (this) {
        SIGNED -> String.format(Locale.US, if (isDeviation) "±%.2f" else "%+.2f", value)
        PROBABILITY -> {
            val prefix = if (isDeviation) "±" else ""
            "$prefix${String.format(Locale.US, "%.1f%%", value * 100.0)}"
        }
    }

    fun fraction(value: Double): Float {
        val raw = if (this == PROBABILITY) value else (value + 10.0) / 20.0
        return raw.coerceIn(0.0, 1.0).toFloat()
    }

    companion object {
        fun fromImportMode(mode: String?): ScoreScaleMode = when (mode?.lowercase()) {
            "classification", "classifier", "probability" -> PROBABILITY
            else -> SIGNED
        }
    }
}

@Composable
fun ScoreGauge(
    title: String,
    value: Double,
    tint: Color,
    modifier: Modifier = Modifier,
    deviation: Double? = null,
    threshold: Double? = null,
    scale: ScoreScaleMode = ScoreScaleMode.SIGNED,
) {
    val trackColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f)
    val zeroColor = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.7f)
    val markerColor = LocalSemanticColors.current.warning

    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Text(
                    text = scale.format(value),
                    style = MaterialTheme.typography.bodyMedium.copy(
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                    ),
                    color = MaterialTheme.colorScheme.onSurface,
                )
                if (deviation != null) {
                    Text(
                        text = scale.format(deviation, isDeviation = true),
                        style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(12.dp),
        ) {
            val barH = 6.dp.toPx()
            val barY = (size.height - barH) / 2f
            val radius = CornerRadius(barH / 2f, barH / 2f)
            drawRoundRect(
                color = trackColor,
                topLeft = Offset(0f, barY),
                size = Size(size.width, barH),
                cornerRadius = radius,
            )
            val baseline = scale.fraction(0.0) * size.width
            val end = scale.fraction(value) * size.width
            val fillLeft = minOf(baseline, end)
            val fillWidth = abs(end - baseline)
            if (fillWidth > 0.5f) {
                drawRoundRect(
                    color = tint,
                    topLeft = Offset(fillLeft, barY),
                    size = Size(fillWidth, barH),
                    cornerRadius = radius,
                )
            }
            if (scale == ScoreScaleMode.SIGNED) {
                drawRect(
                    color = zeroColor,
                    topLeft = Offset(baseline - 0.75.dp.toPx(), 0f),
                    size = Size(1.5.dp.toPx(), size.height),
                )
            }
            if (threshold != null) {
                val tx = scale.fraction(threshold) * size.width
                drawRect(
                    color = markerColor,
                    topLeft = Offset(tx - 1.dp.toPx(), 1.dp.toPx()),
                    size = Size(2.dp.toPx(), size.height - 2.dp.toPx()),
                )
            }
        }

        if (threshold != null) {
            Text(
                text = "Порог ${scale.format(threshold)}",
                style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
fun EmptyStateView(
    title: String,
    icon: ImageVector,
    modifier: Modifier = Modifier,
    message: String? = null,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.size(44.dp),
        )
        Spacer(Modifier.height(12.dp))
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium,
            textAlign = TextAlign.Center,
            color = MaterialTheme.colorScheme.onSurface,
        )
        if (!message.isNullOrBlank()) {
            Spacer(Modifier.height(6.dp))
            Text(
                text = message,
                style = MaterialTheme.typography.bodyMedium,
                textAlign = TextAlign.Center,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.widthIn(max = 420.dp),
            )
        }
        if (!actionLabel.isNullOrBlank() && onAction != null) {
            Spacer(Modifier.height(16.dp))
            Button(onClick = onAction) {
                Text(actionLabel)
            }
        }
    }
}

@Composable
fun LoadingStateView(
    label: String = "Загрузка…",
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        CircularProgressIndicator()
        Spacer(Modifier.height(12.dp))
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
fun ErrorStateView(
    message: String,
    onRetry: () -> Unit,
    modifier: Modifier = Modifier,
) {
    EmptyStateView(
        title = "Ошибка загрузки",
        icon = Icons.Rounded.Refresh,
        message = message,
        actionLabel = "Повторить",
        onAction = onRetry,
        modifier = modifier,
    )
}

@Composable
fun ToastOverlay(
    toast: ToastMessage?,
    modifier: Modifier = Modifier,
) {
    val sem = LocalSemanticColors.current
    Box(
        modifier = modifier
            .fillMaxWidth()
            .padding(top = 8.dp, start = 16.dp, end = 16.dp),
        contentAlignment = Alignment.TopCenter,
    ) {
        AnimatedVisibility(
            visible = toast != null,
            enter = fadeIn() + slideInVertically { -it / 2 },
            exit = fadeOut() + slideOutVertically { -it / 2 },
        ) {
            if (toast != null) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    tonalElevation = 6.dp,
                    shadowElevation = 6.dp,
                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    modifier = Modifier.widthIn(max = 520.dp),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(
                            imageVector = if (toast.isError) Icons.Rounded.Error else Icons.Rounded.CheckCircle,
                            contentDescription = null,
                            tint = if (toast.isError) sem.negative else sem.positive,
                            modifier = Modifier.size(18.dp),
                        )
                        Text(
                            text = toast.text,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun <T> SegmentedOptionBar(
    options: List<T>,
    selected: T,
    labelOf: (T) -> String,
    onSelect: (T) -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        shape = RoundedCornerShape(12.dp),
    ) {
        Row(
            modifier = Modifier.selectableGroup().padding(3.dp),
            horizontalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            options.forEach { option ->
                val active = option == selected
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(9.dp))
                        .background(
                            if (active) MaterialTheme.colorScheme.primaryContainer
                            else Color.Transparent,
                        )
                        .selectable(selected = active, role = Role.Tab, onClick = { onSelect(option) })
                        .heightIn(min = 48.dp)
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = labelOf(option),
                        style = MaterialTheme.typography.labelMedium.copy(
                            fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium,
                        ),
                        color = if (active) MaterialTheme.colorScheme.onPrimaryContainer
                        else MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }
    }
}
