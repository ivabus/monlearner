package dev.ivabus.monlearner.ui.screens.models

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.util.Base64
import android.util.Base64OutputStream
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.ImageSearch
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.*
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okio.BufferedSink
import okio.ByteString
import okio.buffer
import okio.source
import java.io.IOException
import java.util.Locale
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resumeWithException
import kotlin.math.abs
import kotlin.math.roundToInt

private const val GRID = 48
private const val MAX_UPLOAD = 64L * 1024 * 1024

@Serializable
private data class Recommendation(
    val score: Double,
    val mode: String? = null,
    val category: String? = null,
    val revision: String? = null,
    val threshold: Double? = null,
    val std: Double? = null,
    val rank: Double? = null,
    @SerialName("rank_std") val rankStd: Double? = null,
)

@Serializable
private data class Prediction(
    val md5: String,
    val name: String,
    val preview: String,
    val rating: String? = null,
    val gallery: String? = null,
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String = "",
    val page: String? = null,
    val x: Double? = null,
    val y: Double? = null,
    @SerialName("has_xy") val hasXY: Boolean? = null,
    @SerialName("has_rank") val hasRank: Boolean? = null,
    @SerialName("model_revision") val revision: String? = null,
    @SerialName("encoder_name") val encoder: String? = null,
    val recommendation: Recommendation? = null,
    @SerialName("recommendation_error") val recommendationError: String? = null,
) {
    fun inspected(verifiedInSfw: Boolean): InspectedImage {
        val path = when {
            imageId.isBlank() -> ""
            gallery == "default" || gallery == "streaming" ->
                "/api/import-outliers/thumbnail/$imageId/$md5?gallery=$gallery"
            else -> "/api/map/thumbnail/$imageId/$md5"
        }
        return InspectedImage(
            md5 = md5, imageId = imageId.ifBlank { name }, gallery = gallery.orEmpty(),
            previewUrl = path, pageUrl = page, modelScore = recommendation?.score,
            modelRank = recommendation?.rank, rating = rating, sfwVerified = rating == "general" || verifiedInSfw,
        )
    }

    fun heads(allowXY: Boolean): Map<String, String> = buildMap {
        recommendation?.revision?.takeIf { it.isNotBlank() }?.let {
            put("import", it)
            if (hasRank == true || (hasRank == null && recommendation?.rank != null)) put("rank", it)
        }
        if (allowXY && hasXY != false && !revision.isNullOrBlank()) {
            if (x != null) put("x", revision)
            if (y != null) put("y", revision)
        }
    }
}

private class ImageSource(val uri: Uri? = null, val query: String = "", val gallery: String = "")
private class Forecast(val prediction: Prediction, val image: Bitmap, val original: ByteString?) {
    val maps = mutableStateMapOf<String, Overlay>()
}

private class InferenceSession {
    var source by mutableStateOf<ImageSource?>(null)
    var forecast by mutableStateOf<Forecast?>(null)
    var verifiedInSfw = false
    var problem by mutableStateOf<String?>(null)
    var query by mutableStateOf("")
    var gallery by mutableStateOf("")
    var visible by mutableStateOf<Boolean?>(null)
    var showTargetMap by mutableStateOf(false)
    var layer by mutableStateOf(HeatmapLayer.COMBINED)
}

@Serializable
private data class UploadError(val error: String? = null, val message: String? = null)

private suspend fun Call.awaitUpload(): Pair<Int, String> = suspendCancellableCoroutine { continuation ->
    val call = this
    continuation.invokeOnCancellation { call.cancel() }
    call.enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            continuation.resumeWithException(e)
        }

        override fun onResponse(call: Call, response: Response) {
            // Keep cancellation connected until the entire body has been read and closed.
            continuation.resumeWith(runCatching {
                response.use { it.code to it.body?.string().orEmpty() }
            })
        }
    })
}

// postRawData requires a contiguous ByteArray. Keep large uploads segmented for both requests.
private suspend inline fun <reified T> MonLearnerApiClient.postUpload(
    path: String,
    body: RequestBody,
    timeoutSeconds: Long,
): T = withContext(Dispatchers.Default) {
    val request = Request.Builder().url(resolveUrl(path)).post(body).build()
    val http = httpClient.newBuilder()
        .readTimeout(timeoutSeconds, TimeUnit.SECONDS)
        .writeTimeout(timeoutSeconds, TimeUnit.SECONDS)
        .build()
    val (status, text) = http.newCall(request).awaitUpload()
    if (status !in 200..299) {
        val failure = try {
            json.decodeFromString(UploadError.serializer(), text)
        } catch (_: IllegalArgumentException) {
            null
        }
        throw ApiException(status, failure?.error ?: failure?.message ?: text.ifBlank { "HTTP $status" })
    }
    try {
        json.decodeFromString<T>(text)
    } catch (e: IllegalArgumentException) {
        throw ApiException(status, "Ошибка разбора ответа сервера: ${e.message}")
    }
}

private suspend fun predict(
    client: MonLearnerApiClient,
    resolver: ContentResolver,
    source: ImageSource,
): Forecast = withContext(Dispatchers.IO) {
    val original = source.uri?.let { uri ->
        require(uri.scheme == ContentResolver.SCHEME_CONTENT) { "Выберите фото через системную галерею." }
        val stream = resolver.openInputStream(uri) ?: error("Не удалось открыть фото.")
        stream.source().buffer().use {
            require(!it.request(MAX_UPLOAD + 1)) { "Максимальный размер файла — 64 МБ." }
            require(!it.exhausted()) { "Файл пуст." }
            it.readByteString()
        }
    }
    ensureActive()
    val result: Prediction = if (original != null) {
        client.postUpload("/api/inference/file", original.toRequestBody("application/octet-stream".toMediaType()), 180L)
    } else {
        val gallery = if (source.gallery.isBlank()) emptyList() else listOf("gallery" to source.gallery)
        client.post("/api/inference/predict", mapOf("query" to source.query), gallery, timeoutSeconds = 180L)
    }
    val preview = Base64.decode(result.preview, Base64.DEFAULT)
    val image = BitmapFactory.decodeByteArray(preview, 0, preview.size)
        ?: error("Не удалось открыть предпросмотр.")
    Forecast(result.copy(preview = ""), image, original)
}

@Serializable
private data class PatchMap(
    val available: Boolean,
    val problem: String? = null,
    val head: String = "",
    @SerialName("model_revision") val revision: String? = null,
    @SerialName("grid_rows") val rows: Int = 0,
    @SerialName("grid_cols") val cols: Int = 0,
    @SerialName("content_box") val box: List<Float> = emptyList(),
    val combined: List<Float> = emptyList(),
    val dino: List<Float>? = null,
    val siglip: List<Float>? = null,
    @SerialName("dino_share") val dinoShare: Float? = null,
    @SerialName("siglip_share") val siglipShare: Float? = null,
) {
    fun overlay(target: String, expected: String): Overlay {
        fun valid(grid: List<Float>) = grid.size == GRID * GRID && grid.all { it.isFinite() }
        check(available) { problem ?: "Хитмап недоступен." }
        check(revision == null || revision == expected) { "Модель изменилась. Повторите прогноз." }
        check(head == target && rows == GRID && cols == GRID && valid(combined) &&
            box.size == 4 && box.all { it in 0f..1f } &&
            box[0] < box[2] && box[1] < box[3]
        ) { "Сервер вернул некорректную карту 48×48." }
        val grids = buildMap {
            put(HeatmapLayer.COMBINED, combined.toFloatArray())
            dino?.takeIf(::valid)?.let { put(HeatmapLayer.DINO, it.toFloatArray()) }
            siglip?.takeIf(::valid)?.let { put(HeatmapLayer.SIGLIP, it.toFloatArray()) }
        }
        return Overlay(grids, box, dinoShare, siglipShare)
    }
}

private enum class HeatmapLayer(val title: String) {
    COMBINED("Общий"), DINO("DINOv3"), SIGLIP("SigLIP 2"),
}

private class Overlay(
    val grids: Map<HeatmapLayer, FloatArray>,
    val box: List<Float>,
    val dinoShare: Float?,
    val siglipShare: Float?,
) {
    // Rasterize once on the same worker as the response, outside Compose's draw pass.
    val bitmaps = grids.mapValues { (_, grid) -> renderHeatmap(grid) }
}

private fun renderHeatmap(grid: FloatArray): Bitmap {
    val side = GRID * 4
    // Match pixel centers. Interpolate signed contributions so opposite signs cancel before coloring.
    val positions = FloatArray(side) { ((it + 0.5f) * GRID / side - 0.5f).coerceIn(0f, GRID - 1f) }
    val pixels = IntArray(side * side) { index ->
        val x = positions[index % side]
        val y = positions[index / side]
        val left = x.toInt()
        val right = minOf(left + 1, GRID - 1)
        val top = y.toInt() * GRID
        val bottom = minOf(y.toInt() + 1, GRID - 1) * GRID
        val dx = x - left
        val dy = y - y.toInt()
        val a = grid[top + left] * (1f - dx) + grid[top + right] * dx
        val b = grid[bottom + left] * (1f - dx) + grid[bottom + right] * dx
        val value = (a * (1f - dy) + b * dy).coerceIn(-1f, 1f)
        val alpha = (255 * abs(value)).roundToInt()
        (alpha shl 24) or (if (value > 0f) 0x22C55E else 0xEF4444)
    }
    return Bitmap.createBitmap(pixels, side, side, Bitmap.Config.ARGB_8888)
}

private class HeatmapBody(header: String, private val original: ByteString) : RequestBody() {
    private val prefix = (header.dropLast(1) + ",\"data\":\"").encodeToByteArray()

    override fun contentType() = "application/json".toMediaType()
    override fun contentLength() = prefix.size + 4L * ((original.size + 2) / 3) + 2

    override fun writeTo(sink: BufferedSink) {
        sink.write(prefix)
        // Finalize Base64 padding before the JSON suffix, leaving OkHttp's sink open.
        Base64OutputStream(sink.outputStream(), Base64.NO_WRAP or Base64.NO_CLOSE).use { encoder ->
            val chunk = ByteArray(32 * 1024)
            for (start in 0 until original.size step chunk.size) {
                val count = minOf(chunk.size, original.size - start)
                original.copyInto(start, chunk, 0, count)
                encoder.write(chunk, 0, count)
            }
        }
        sink.writeUtf8("\"}")
    }
}

private suspend fun Forecast.fetchMap(
    client: MonLearnerApiClient,
    head: String,
    revision: String,
): Overlay = withContext(Dispatchers.Default) {
    val request = buildJsonObject {
        put("head", head)
        put("expected_revision", revision)
        put("subpixel", 2)
        if (original == null) {
            put("md5", prediction.md5)
            prediction.gallery?.takeIf { it.isNotBlank() }?.let { put("gallery", it) }
            if (prediction.imageId.isNotBlank()) put("image_id", prediction.imageId)
        }
    }.toString()
    ensureActive()
    val path = "/api/inference/heatmap"
    val map: PatchMap = if (original == null) {
        client.postRawData(path, request.encodeToByteArray(), "application/json", timeoutSeconds = 240L)
    } else {
        client.postUpload(path, HeatmapBody(request, original), timeoutSeconds = 240L)
    }
    map.overlay(head, revision)
}

@Composable
fun InferenceScreen(appState: AppState) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) appState.pendingInferenceUri = uri
    }
    if (appState.isTogglingSfw || appState.sfwReconcilePending) {
        LoadingStateView("Обновление режима SFW…")
        return
    }
    key(appState.client, appState.sfwNonce, appState.sfw) {
        InferenceContent(appState) {
            picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
    }
}

@Composable
private fun InferenceContent(appState: AppState, pick: () -> Unit) {
    val client = appState.client
    val requestSfwNonce = appState.sfwNonce
    val resolver = LocalContext.current.contentResolver
    val scroll = rememberScrollState()
    val scope = rememberCoroutineScope()
    val session = remember { appState.getOrPutSfwSession("inference.session") { InferenceSession() } }
    var retry by remember { mutableIntStateOf(0) }
    var preferencesReady by remember { mutableStateOf(false) }
    var opacity by remember { mutableFloatStateOf(0.72f) }
    var preferredHead by remember { mutableStateOf("import") }
    val active = appState.selectedSection == AppSection.INFERENCE && !appState.showingMoreRoot

    fun current() = client === appState.client && requestSfwNonce == appState.sfwNonce &&
        !appState.isTogglingSfw && !appState.sfwReconcilePending &&
        appState.selectedSection == AppSection.INFERENCE && !appState.showingMoreRoot

    fun select(next: ImageSource?) {
        session.forecast = null
        session.verifiedInSfw = false
        session.showTargetMap = false
        session.problem = null
        session.source = next
        if (current()) appState.clearInspector()
    }

    fun forbidden(message: String) {
        if (!current()) return
        select(null)
        session.problem = message
        // SFW content refusals also use 403. Recheck auth and SFW before restoring the screen.
        if (message.contains("SFW", ignoreCase = true)) {
            appState.backgroundScope.launch {
                if (client === appState.client && requestSfwNonce == appState.sfwNonce) appState.bootstrap()
            }
        }
    }

    fun outOfMemory() {
        if (!current()) return
        select(null)
        val message = "Недостаточно памяти для этого изображения. Выберите файл меньшего размера."
        session.problem = message
        appState.showToast(message, isError = true)
    }

    LaunchedEffect(Unit) {
        preferredHead = appState.getPreferenceString("inference.head") ?: "import"
        opacity = appState.getPreferenceString("inference.opacity")?.toFloatOrNull()
            ?.takeIf { it in 0f..1f } ?: 0.72f
        val savedVisible = appState.getPreferenceString("inference.visible")?.toBooleanStrictOrNull()
        if (session.visible == null) session.visible = savedVisible ?: true
        preferencesReady = true
    }
    LaunchedEffect(active, appState.pendingInferenceUri, appState.pendingInferenceTarget) {
        if (!active || !current()) return@LaunchedEffect
        val uri = appState.pendingInferenceUri
        val target = appState.pendingInferenceTarget
        when {
            uri != null -> {
                appState.pendingInferenceUri = null
                appState.pendingInferenceTarget = null
                select(ImageSource(uri = uri))
            }
            target != null -> {
                appState.pendingInferenceTarget = null
                val loaded = session.forecast
                if (loaded != null && target.gallery == loaded.prediction.gallery.orEmpty() &&
                    target.md5.equals(loaded.prediction.md5, ignoreCase = true)
                ) {
                    session.showTargetMap = true
                    scroll.scrollTo(0)
                    return@LaunchedEffect
                }
                session.query = target.md5
                session.gallery = target.gallery
                select(ImageSource(query = target.md5, gallery = target.gallery))
                session.showTargetMap = true
            }
        }
    }
    val source = session.source
    LaunchedEffect(active, source, retry) {
        val input = source ?: return@LaunchedEffect
        if (!current() || input !== session.source || session.forecast != null || session.problem != null) {
            return@LaunchedEffect
        }
        launch { scroll.scrollTo(0) }
        try {
            val result = predict(client, resolver, input)
            if (current() && input === session.source) {
                session.verifiedInSfw = appState.sfw && requestSfwNonce == appState.sfwNonce
                session.forecast = result
            }
        } catch (_: OutOfMemoryError) {
            currentCoroutineContext().ensureActive()
            if (input === session.source) outOfMemory()
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            currentCoroutineContext().ensureActive()
            if (!current() || input !== session.source) return@LaunchedEffect
            appState.handleUnauthorizedIfCurrent(client, e)
            if (e is ApiException && e.status == 403) forbidden(e.message)
            else session.problem = e.message ?: "Не удалось рассчитать прогноз."
        }
    }
    LaunchedEffect(session.forecast, active, appState.showInspector) {
        if (!current()) return@LaunchedEffect
        val item = session.forecast?.prediction?.inspected(session.verifiedInSfw)
        if (item == null) appState.clearInspector()
        else if (item != appState.inspectedImage) appState.inspect(item, openPanel = false)
    }

    Column(
        Modifier.fillMaxSize().verticalScroll(scroll).imePadding().padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        val result = session.forecast
        val failure = session.problem
        when {
            result != null && preferencesReady -> key(result) {
                ForecastPreview(
                    appState, client, appState.config?.hasXY != false, result,
                    visible = session.showTargetMap || session.visible == true,
                    onVisible = { visible ->
                        session.showTargetMap = false
                        session.visible = visible
                        appState.backgroundScope.launch {
                            appState.putPreferenceString("inference.visible", visible.toString())
                        }
                    },
                    preferredLayer = session.layer,
                    onLayer = { session.layer = it },
                    preferredHead = preferredHead,
                    onHead = {
                        preferredHead = it
                        scope.launch { appState.putPreferenceString("inference.head", it) }
                    },
                    opacity = opacity,
                    onOpacity = { opacity = it },
                    saveOpacity = { scope.launch { appState.putPreferenceString("inference.opacity", opacity.toString()) } },
                    forbidden = { if (result === session.forecast) forbidden(it) },
                    onOutOfMemory = { if (result === session.forecast) outOfMemory() },
                )
            }
            failure != null -> {
                Text(failure, color = MaterialTheme.colorScheme.error)
                if (source != null) TextButton(onClick = { session.problem = null; retry++ }) { Text("Повторить") }
            }
            source != null -> LoadingStateView("Расчёт прогноза…", Modifier.height(170.dp))
            else -> EmptyStateView(
                "Прогноз и хитмап", Icons.Rounded.ImageSearch,
                message = "Выберите фото, найдите изображение в Monbooru или откройте «Хитмап» в инспекторе.",
            )
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = pick) {
                Icon(Icons.Rounded.AddPhotoAlternate, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text("Выбрать фото")
            }
            if (source != null) TextButton(onClick = { select(null) }) {
                Text(if (result == null && failure == null) "Отменить" else "Очистить")
            }
            if (result != null) IconButton(onClick = { select(source); retry++ }) {
                Icon(Icons.Rounded.Refresh, "Повторить прогноз")
            }
        }
        if (appState.sfw) {
            Text("SFW · только проверенные изображения general", style = MaterialTheme.typography.bodySmall)
        }
        if (result != null) PredictionScores(appState, result.prediction)
        MonbooruSearch(session, ::select)
        Diagnostics(appState)
    }
}

@Composable
private fun MonbooruSearch(session: InferenceSession, select: (ImageSource) -> Unit) {
    val focus = LocalFocusManager.current
    fun submit(query: String) {
        focus.clearFocus()
        select(ImageSource(query = query.trim(), gallery = session.gallery))
    }
    OutlinedCard(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedTextField(
                value = session.query,
                onValueChange = { session.query = it },
                label = { Text("Запрос Monbooru, ID или MD5") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth(),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = { submit(session.query) }),
            )
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("", "default", "streaming", session.gallery).distinct().forEach { gallery ->
                    FilterChip(
                        selected = session.gallery == gallery,
                        onClick = { session.gallery = gallery },
                        label = { Text(gallery.ifEmpty { "Все" }) },
                    )
                }
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { submit(session.query) }, enabled = session.query.isNotBlank()) { Text("Оценить") }
                OutlinedButton(onClick = { submit("") }) { Text("Случайное") }
            }
        }
    }
}

@Composable
private fun ForecastPreview(
    appState: AppState,
    client: MonLearnerApiClient,
    allowXY: Boolean,
    result: Forecast,
    visible: Boolean,
    onVisible: (Boolean) -> Unit,
    preferredLayer: HeatmapLayer,
    onLayer: (HeatmapLayer) -> Unit,
    preferredHead: String,
    onHead: (String) -> Unit,
    opacity: Float,
    onOpacity: (Float) -> Unit,
    saveOpacity: () -> Unit,
    forbidden: (String) -> Unit,
    onOutOfMemory: () -> Unit,
) {
    val haptic = LocalHapticFeedback.current
    val heads = result.prediction.heads(allowXY)
    val head = preferredHead.takeIf { it in heads } ?: heads.keys.firstOrNull()
    val maps = result.maps
    val overlay = if (visible && head != null) maps[head] else null
    val layer = if (overlay?.grids?.containsKey(preferredLayer) == true) preferredLayer else HeatmapLayer.COMBINED
    var error by remember(head, visible) { mutableStateOf<String?>(null) }
    var attempt by remember { mutableIntStateOf(0) }
    LaunchedEffect(visible, head, attempt) {
        if (!visible || head == null || head in maps) return@LaunchedEffect
        try {
            maps[head] = result.fetchMap(client, head, heads.getValue(head))
        } catch (_: OutOfMemoryError) {
            currentCoroutineContext().ensureActive()
            onOutOfMemory()
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            currentCoroutineContext().ensureActive()
            appState.handleUnauthorizedIfCurrent(client, e)
            if (e is ApiException && e.status == 403) forbidden(e.message)
            else error = e.message ?: "Не удалось рассчитать хитмап."
        }
    }

    val image = remember(result) { result.image.asImageBitmap() }
    val paint = remember { Paint(Paint.FILTER_BITMAP_FLAG) }
    Image(
        bitmap = image, contentDescription = result.prediction.name, contentScale = ContentScale.FillBounds,
        modifier = Modifier.heightIn(max = 440.dp).aspectRatio(image.width.toFloat() / image.height)
            .clip(MaterialTheme.shapes.large)
            .drawWithContent {
                drawContent()
                if (overlay != null) {
                    // Align the fractional unpadded region with the preview, clipping the rest.
                    val box = overlay.box
                    val w = size.width / (box[2] - box[0])
                    val h = size.height / (box[3] - box[1])
                    val dest = RectF(-box[0] * w, -box[1] * h, (1f - box[0]) * w, (1f - box[1]) * h)
                    paint.alpha = (opacity * 255).roundToInt()
                    drawContext.canvas.nativeCanvas.drawBitmap(overlay.bitmaps.getValue(layer), null, dest, paint)
                }
            },
    )
    if (head == null) {
        Text("Нет доступной модели для хитмапа.")
        return
    }
    Column(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Хитмап 48×48", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
            Switch(
                checked = visible, onCheckedChange = onVisible,
                modifier = Modifier.semantics { contentDescription = "Показать хитмап" },
            )
        }
        if (visible) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                heads.keys.forEach { axis ->
                    FilterChip(
                        selected = axis == head,
                        onClick = {
                            if (axis != head) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onHead(axis)
                            }
                        },
                        label = { Text(axis.replaceFirstChar { it.uppercase() }) },
                    )
                }
            }
            when {
                error != null -> {
                    Text(error.orEmpty(), color = MaterialTheme.colorScheme.error)
                    TextButton(onClick = { error = null; attempt++ }) { Text("Повторить") }
                }
                overlay == null -> {
                    Text("Расчёт карты влияния…", style = MaterialTheme.typography.bodySmall)
                    LinearProgressIndicator(Modifier.fillMaxWidth().padding(vertical = 8.dp))
                }
                else -> {
                    if (overlay.grids.size > 1) {
                        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            overlay.grids.keys.forEach { option ->
                                FilterChip(
                                    selected = layer == option,
                                    onClick = { onLayer(option) },
                                    label = { Text(option.title) },
                                )
                            }
                        }
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Непрозрачность", style = MaterialTheme.typography.labelMedium)
                        Slider(
                            value = opacity, onValueChange = onOpacity, onValueChangeFinished = saveOpacity,
                            modifier = Modifier.weight(1f).padding(horizontal = 8.dp)
                                .semantics { contentDescription = "Непрозрачность хитмапа" },
                        )
                        Text("${(opacity * 100).roundToInt()} %", style = MaterialTheme.typography.labelMedium)
                    }
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        MetricPill("+ Зелёный", tint = Color(0xFF22C55E))
                        MetricPill("− Красный", tint = Color(0xFFEF4444))
                        overlay.dinoShare?.let { MetricPill("DINOv3 ${(it * 100).roundToInt()} %") }
                        overlay.siglipShare?.let { MetricPill("SigLIP 2 ${(it * 100).roundToInt()} %") }
                    }
                }
            }
        }
    }
}

@Composable
private fun PredictionScores(appState: AppState, result: Prediction) {
    OutlinedCard(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text(result.name, style = MaterialTheme.typography.titleMedium)
            result.recommendation?.let { rec ->
                val label = when (rec.category) {
                    "recommended" -> "Рекомендуется"
                    "uncertain" -> "Сомнительно"
                    "rejected" -> "Не рекомендуется"
                    else -> null
                }
                val tint = ScoreColors.forCategory(rec.category)
                if (label != null) MetricPill(label, tint = tint, monospaced = false)
                ScoreGauge(
                    "Импорт", rec.score, tint, deviation = rec.std, threshold = rec.threshold,
                    scale = ScoreScaleMode.fromImportMode(rec.mode),
                )
                rec.rank?.let { ScoreGauge("Rank", it, LocalSemanticColors.current.purple, deviation = rec.rankStd) }
            }
            result.recommendationError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            if (result.hasXY != false && appState.config?.hasXY != false) {
                result.x?.let { ScoreGauge(appState.axes.styleAxisTitle, it, LocalSemanticColors.current.info) }
                result.y?.let { ScoreGauge(appState.axes.qualityAxisTitle, it, LocalSemanticColors.current.teal) }
            }
            result.encoder?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
        }
    }
}

@Serializable
private data class RuntimeMetrics(val queued: Queue, val operations: Map<String, Timing>) {
    @Serializable
    data class Queue(val interactive: Int, val background: Int)

    @Serializable
    data class Timing(
        val samples: Int,
        @SerialName("wait_p95_ms") val waitMs: Int,
        @SerialName("work_p95_ms") val workMs: Int,
    )
}

@Serializable
private data class Weights(
    val xy: Snapshot? = null,
    @SerialName("import") val recommender: Snapshot? = null,
) {
    @Serializable
    data class Snapshot(val revision: String, val layers: Map<String, List<Tensor>>)

    @Serializable
    data class Tensor(val name: String, val shape: List<Int>, val range: List<Double> = emptyList())
}

@Serializable
private data class Comparison(
    val available: Boolean,
    val problem: String? = null,
    val compared: Int = 0,
    @SerialName("active_revision") val active: String? = null,
    @SerialName("candidate_revision") val candidate: String? = null,
    @SerialName("active_metrics") val baseline: Map<String, Double?> = emptyMap(),
    @SerialName("candidate_metrics") val trained: Map<String, Double?> = emptyMap(),
    @SerialName("delta_metrics") val delta: Map<String, Double?> = emptyMap(),
    @SerialName("threshold_flips") val flips: Flips? = null,
) {
    @Serializable
    data class Flips(
        val total: Int,
        @SerialName("to_recommended") val recommended: Int,
        @SerialName("to_rejected") val rejected: Int,
    )
}

private fun Double?.decimal() = this?.let { String.format(Locale.US, "%.4f", it) } ?: "—"

@Composable
private fun Diagnostics(appState: AppState) {
    val client = appState.client
    ReportCard("Метрики рантайма") {
        ReportContent(appState, load = { client.get<RuntimeMetrics>("/api/inference/metrics") }) { stats ->
            Text("В очереди · интерактивных ${stats.queued.interactive}, фоновых ${stats.queued.background}")
            stats.operations.toSortedMap().forEach { (name, time) ->
                Text("$name × ${time.samples}", style = MaterialTheme.typography.labelLarge)
                Text(
                    "p95 · ожидание ${time.waitMs} мс · расчёт ${time.workMs} мс",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
    ReportCard("Веса моделей") {
        ReportContent(appState, load = { client.get<Weights>("/api/inference/weights") }) { weights ->
            if (weights.recommender == null && weights.xy == null) Text("Нет загруженных моделей.")
            listOf("Import" to weights.recommender, "X/Y" to weights.xy).forEach { (title, snapshot) ->
                if (snapshot != null) {
                    Text("$title · ${snapshot.revision}", style = MaterialTheme.typography.titleSmall)
                    snapshot.layers.forEach { (axis, tensors) ->
                        key(title, axis) {
                            var expanded by remember { mutableStateOf(false) }
                            TextButton(onClick = { expanded = !expanded }) {
                                Text("$axis · тензоров ${tensors.size}")
                                Icon(if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, null)
                            }
                            if (expanded) tensors.forEach { tensor ->
                                val shape = tensor.shape.joinToString(" × ")
                                val range = tensor.range.joinToString(" … ") { it.decimal() }
                                Text(
                                    "${tensor.name} · $shape\n$range",
                                    style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
    ReportCard("Сравнение моделей") {
        var xy by remember(appState.hasXY) { mutableStateOf(false) }
        if (appState.hasXY) {
            SegmentedOptionBar(listOf(false, true), xy, { if (it) "X/Y" else "Import" }, { xy = it })
        }
        key(xy) {
            ReportContent(appState, load = {
                client.get<Comparison>("/api/models/compare", listOf("kind" to if (xy) "xy" else "import"))
            }) { comparison ->
                if (!comparison.available) {
                    Text(comparison.problem ?: "Нет кандидата для сравнения.")
                } else {
                    Text("Сравнено изображений · ${comparison.compared}")
                    Text("Активная · ${comparison.active ?: "—"}\nКандидат · ${comparison.candidate ?: "—"}")
                    comparison.flips?.let {
                        Text("Смен решений · ${it.total}  ·  импорт ${it.recommended}  ·  отказ ${it.rejected}")
                    }
                    val names = comparison.baseline.keys + comparison.trained.keys + comparison.delta.keys
                    names.sorted().forEach { name ->
                        HorizontalDivider()
                        Text(name, style = MaterialTheme.typography.labelLarge)
                        Text(
                            "${comparison.baseline[name].decimal()} → ${comparison.trained[name].decimal()}" +
                                "  Δ ${comparison.delta[name].decimal()}",
                            style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ReportCard(title: String, content: @Composable () -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    OutlinedCard(Modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth().clickable { expanded = !expanded }.padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(title, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
            Icon(if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, null)
        }
        if (expanded) {
            Column(
                Modifier.padding(start = 16.dp, end = 16.dp, bottom = 8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) { content() }
        }
    }
}

@Composable
private fun <T : Any> ReportContent(appState: AppState, load: suspend () -> T, content: @Composable (T) -> Unit) {
    val client = appState.client
    var attempt by remember { mutableIntStateOf(0) }
    var result by remember(attempt) { mutableStateOf<T?>(null) }
    var error by remember(attempt) { mutableStateOf<String?>(null) }
    LaunchedEffect(attempt) {
        try {
            result = withContext(Dispatchers.Default) { load() }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            currentCoroutineContext().ensureActive()
            appState.handleUnauthorizedIfCurrent(client, e)
            error = e.message ?: "Ошибка загрузки."
        }
    }
    val data = result
    when {
        data != null -> content(data)
        error != null -> Text(error.orEmpty(), color = MaterialTheme.colorScheme.error)
        else -> LinearProgressIndicator(Modifier.fillMaxWidth())
    }
    if (data != null || error != null) TextButton(onClick = { attempt++ }) {
        Icon(Icons.Rounded.Refresh, null)
        Spacer(Modifier.width(6.dp))
        Text("Обновить")
    }
}
