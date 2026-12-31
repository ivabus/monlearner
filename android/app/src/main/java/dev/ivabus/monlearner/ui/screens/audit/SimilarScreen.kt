package dev.ivabus.monlearner.ui.screens.audit

import android.text.format.Formatter
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.Axes
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.*
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.*
import kotlin.math.abs
import kotlin.math.hypot

@Serializable
private data class SimilarFilters(
    val mode: String = "xy",
    val metric: String = "phash",
    val axis: String = "both",
    val bits: Int = 6,
    val similarity: Double = 90.0,
    val gap: Double = 3.0,
) {
    val xy get() = mode == "xy"
    val phash get() = metric == "phash"
    val summary get() = buildString {
        append(if (xy) "X/Y" else "Импорт")
        append(if (phash) " · pHash ≤ $bits бит" else " · Сходство ≥ ${similarity.auditNumber()}%")
        if (xy) append(" · Δ${if (axis == "both") "" else axis.uppercase()} ≥ ${gap.auditNumber()}")
    }

    fun query(page: Int, refresh: Boolean) = buildList {
        add("mode" to mode)
        add("metric" to metric)
        if (phash) add("max_bits" to bits.toString()) else add("min_similarity" to similarity.toString())
        if (xy) {
            add("axis" to axis)
            add("min_gap" to gap.toString())
        }
        add("page" to page.toString())
        if (page > 1) add("continuation" to "1") else if (refresh) add("refresh" to "1")
    }
}

@Serializable
private data class Dimensions(val width: Int, val height: Int, @SerialName("file_size") val bytes: Long? = null)

@Serializable
private data class SimilarImage(
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val id: String,
    val md5: String,
    val x: Double? = null, val y: Double? = null,
    val size: Dimensions? = null,
    val gallery: String? = null, val label: Int? = null, val page: String? = null,
) {
    val path get() = "$id/$md5"
    val key get() = "${gallery.orEmpty()}/$path"
    val suffix get() = path + (gallery?.let { "?gallery=${MonLearnerApiClient.encodeQueryComponent(it)}" } ?: "")
    fun entry() = ratingEntry(id, md5, requireNotNull(x), requireNotNull(y))
    fun inspection(sfw: Boolean) = InspectedImage(
        md5, id, gallery.orEmpty(),
        if (gallery == null) "/api/map/image/$path" else "/api/import-outliers/image/$suffix",
        "/api/similar/original/$suffix", pageUrl = page, label = label, sfwVerified = sfw,
    )
}

@Serializable
private data class SimilarPair(
    val left: SimilarImage, val right: SimilarImage,
    val bits: Int? = null, val similarity: Double? = null,
    val gap: Double? = null,
    val smaller: Int? = null,
    @SerialName("affected_count") val affected: Int = 0,
    @SerialName("affected_revision") val revision: String? = null,
) {
    val key get() = if (left.key < right.key) "${left.key}|${right.key}" else "${right.key}|${left.key}"
    val target get() = when (smaller) {
        0 -> left
        1 -> right
        else -> null
    }
    fun removal(kept: SimilarImage? = null) = buildJsonObject {
        put("smaller", requireNotNull(smaller))
        if (kept != null) {
            put("x", requireNotNull(kept.x))
            put("y", requireNotNull(kept.y))
        }
        put("affected_count", affected)
        revision?.let { put("affected_revision", it) }
        putJsonArray("entries") {
            add(left.entry())
            add(right.entry())
        }
    }

    fun edits(updated: List<SimilarImage>) = buildJsonObject {
        putJsonArray("entries") {
            listOf(left, right).zip(updated).forEach { (old, new) ->
                if (old != new) add(buildJsonObject {
                    old.entry().forEach { (key, value) -> put(key, value) }
                    putJsonObject("changes") {
                        put("x", requireNotNull(new.x))
                        put("y", requireNotNull(new.y))
                    }
                })
            }
        }
    }
}

private enum class LabelAction(val wire: String, val title: String, val left: Boolean, val right: Boolean) {
    IMPORT("import", "Импортировать обе", true, true),
    REJECT("reject", "Отклонить обе", false, false),
    KEEP_LEFT("keep-left", "Оставить левую", true, false),
    KEEP_RIGHT("keep-right", "Оставить правую", false, true),
}

private data class LabelChange(val pair: SimilarPair, val action: LabelAction) {
    fun body() = buildJsonObject {
        put("action", action.wire)
        putJsonArray("entries") {
            for (image in listOf(pair.left, pair.right)) add(buildJsonObject {
                put("image_id", image.id)
                put("md5", image.md5)
                put("gallery", requireNotNull(image.gallery))
                put("label", requireNotNull(image.label))
            })
        }
    }
}

private data class RemoveRequest(val pair: SimilarPair, val kept: SimilarImage? = null)

@Serializable
private data class LabelReply(val entries: List<SimilarImage>)

private class SimilarWrites {
    var saving by mutableStateOf(false)
    var revision by mutableIntStateOf(0)
    var conflict by mutableStateOf<Removal?>(null)
}

@Serializable
private data class SimilarReport(
    val axes: Axes? = null,
    val pairs: List<SimilarPair>, val count: Int, val page: Int, val pages: Int,
    val covered: Int, val rated: Int, val warning: String? = null,
) {
    // Apply acknowledged changes to every visible occurrence while the server recomputes ranks.
    fun updated(filters: SimilarFilters, changes: List<SimilarImage>, removed: SimilarImage? = null): SimilarReport {
        fun update(image: SimilarImage): SimilarImage? {
            if (image.key == removed?.key) return null
            val change = changes.firstOrNull { it.key == image.key } ?: return image
            if (image.gallery == "streaming" && change.label == 1) return null
            return image.copy(x = change.x, y = change.y, label = change.label)
        }
        val remaining = pairs.mapNotNull { pair ->
            val left = update(pair.left) ?: return@mapNotNull null
            val right = update(pair.right) ?: return@mapNotNull null
            if (left === pair.left && right === pair.right) return@mapNotNull pair
            if (!filters.xy) {
                if (left.label == right.label) return@mapNotNull null
                return@mapNotNull pair.copy(left = left, right = right)
            }
            val dx = (left.x ?: return@mapNotNull pair) - (right.x ?: return@mapNotNull pair)
            val dy = (left.y ?: return@mapNotNull pair) - (right.y ?: return@mapNotNull pair)
            val gap = when (filters.axis) {
                "x" -> abs(dx)
                "y" -> abs(dy)
                else -> hypot(dx, dy)
            }
            if (gap <= 0 || gap < filters.gap) null else pair.copy(left = left, right = right, gap = gap)
        }
        return copy(pairs = remaining, count = count - (pairs.size - remaining.size))
    }
}

@Serializable
private data class Removal(
    val removed: JsonObject, val aliases: JsonArray? = null, val kept: JsonObject? = null,
    @SerialName("affected_count") val affected: Int,
) {
    fun restoreBody() = buildJsonObject {
        // The saved rating belongs at the root, with the original timestamp and pHash intact.
        removed.forEach { (k, v) -> put(k, v) }
        put("aliases", aliases ?: JsonArray(emptyList()))
        kept?.let { put("kept", it) }
    }
}

@Composable
fun SimilarScreen(appState: AppState) {
    AuditPreferences(appState, "audit.similar.filters", SimilarFilters.serializer(), SimilarFilters()) { saved, change ->
        val embeddings = appState.config?.similarityEnabled != false
        val filters = saved.copy(
            mode = if (appState.hasXY) saved.mode else "recommender",
            metric = if (embeddings) saved.metric else "phash",
        )
        AuditScope(appState) {
            SimilarResults(appState, filters, embeddings, change)
        }
    }
}

@Composable
private fun SimilarResults(
    appState: AppState, filters: SimilarFilters, embeddings: Boolean, change: (SimilarFilters) -> Unit,
) {
    val client = appState.client
    val nonce = appState.sfwNonce
    val haptic = LocalHapticFeedback.current
    val undo = remember { appState.getOrPutSfwSession("similar.undo") { mutableStateListOf<Removal>() } }
    val writes = remember { appState.getOrPutSfwSession("similar.writes") { SimilarWrites() } }
    val saving = writes.saving
    var revision by remember(filters) { mutableIntStateOf(0) }
    var settings by remember { mutableStateOf(false) }
    var editing by remember(filters) { mutableStateOf<SimilarPair?>(null) }
    var removing by remember(filters) { mutableStateOf<RemoveRequest?>(null) }
    var labeling by remember(filters) { mutableStateOf<LabelChange?>(null) }
    var saveError by remember(editing, removing, labeling) { mutableStateOf<String?>(null) }
    var report by remember(filters, revision) { mutableStateOf<SimilarReport?>(null) }
    var failure by remember(filters, revision) { mutableStateOf<String?>(null) }
    var requested by remember(filters, revision) { mutableIntStateOf(1) }
    var applied by remember(filters, revision) { mutableIntStateOf(writes.revision) }
    var retry by remember { mutableIntStateOf(0) }

    LaunchedEffect(filters, revision, requested, retry, writes.revision) {
        failure = null
        try {
            // Writes can change rank and page boundaries. Keep the existing grid mounted and
            // reconcile the loaded range by pair key, retaining the relative order of surviving cards.
            val generation = writes.revision
            val reconcile = applied != generation
            val old = report?.pairs.orEmpty()
            val fresh = linkedMapOf<String, SimilarPair>()
            var page = if (reconcile) 1 else requested
            var result: SimilarReport
            while (true) {
                val query = filters.query(page, refresh = !reconcile && revision > 0) + appState.auditQuery()
                result = client.get<SimilarReport>("/api/similar", query)
                check(result.page == page) { "Список пар изменился. Обновите результаты." }
                result.pairs.associateByTo(fresh) { it.key }
                if (page >= minOf(requested, result.pages)) break
                page++
            }
            appState.verifyAuditReport(nonce)
            if (generation != writes.revision) return@LaunchedEffect
            val combined = if (reconcile) old.mapNotNull { fresh.remove(it.key) } + fresh.values
                else (old + fresh.values).distinctBy { it.key }
            report = result.copy(pairs = combined)
            applied = generation
            val selected = appState.inspectedImage?.identity
            if (selected != null && appState.selectedSection == AppSection.SIMILAR &&
                appState.inspectorHistory.isEmpty() && combined.none {
                    it.left.inspection(appState.sfw).identity == selected || it.right.inspection(appState.sfw).identity == selected
                }
            ) appState.clearInspector()
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (appState.handleUnauthorizedIfCurrent(client, e)) return@LaunchedEffect
            failure = e.message ?: "Не удалось загрузить пары"
        }
    }

    fun save(message: String, restoring: Removal? = null, action: suspend () -> Unit) {
        if (writes.saving || client !== appState.client || nonce != appState.sfwNonce || appState.isTogglingSfw) return
        saveError = null
        writes.saving = true
        appState.backgroundScope.launch {
            try {
                action()
                if (nonce != appState.sfwNonce || client !== appState.client) return@launch
                editing = null
                removing = null
                labeling = null
                writes.revision++
                if (appState.selectedSection == AppSection.SIMILAR) {
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    appState.refreshInspector()
                }
                appState.showToast(message)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (appState.handleUnauthorizedIfCurrent(client, e) || nonce != appState.sfwNonce) return@launch
                val reason = e.message ?: "Не удалось сохранить изменения"
                if (restoring != null && e is ApiException && e.status == 409) writes.conflict = restoring
                if (editing != null || removing != null || labeling != null) saveError = reason
                else appState.showToast(reason, isError = true)
            } finally {
                writes.saving = false
            }
        }
    }

    val loaded = report
    val error = failure
    val reconciling = applied != writes.revision
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(filters.summary, style = MaterialTheme.typography.labelLarge)
                if (loaded != null) Text("Пар ${loaded.count} · Сравнено ${loaded.covered} из ${loaded.rated}",
                    style = MaterialTheme.typography.bodySmall)
            }
            IconButton({ settings = true }, enabled = !saving) { Icon(Icons.Rounded.Tune, "Условия поиска") }
            IconButton({ revision++ }, enabled = !saving) { Icon(Icons.Rounded.Refresh, "Обновить") }
        }
        undo.lastOrNull()?.let { last ->
            FlowRow(Modifier.fillMaxWidth().padding(horizontal = 12.dp)) {
                val id = last.removed["image_id"]?.jsonPrimitive?.content.orEmpty()
                Text("#$id · Удалено оценок ${last.affected}", style = MaterialTheme.typography.bodySmall)
                TextButton(enabled = !saving, onClick = {
                    save("Оценки восстановлены", restoring = last) {
                        client.postUnit("/api/rating-restore", last.restoreBody(), appState.auditQuery())
                        undo.removeAt(undo.lastIndex)
                        writes.conflict = null
                    }
                }) { Text("Восстановить") }
                if (writes.conflict === last) TextButton(enabled = !saving, onClick = {
                    if (undo.lastOrNull() === last) undo.removeAt(undo.lastIndex)
                    writes.conflict = null
                }) { Text("Пропустить конфликт", color = MaterialTheme.colorScheme.error) }
            }
        }
        if (saving || (reconciling && error == null)) LinearProgressIndicator(Modifier.fillMaxWidth())
        if (reconciling && error != null && loaded != null) {
            TextButton({ retry++ }) { Text("$error · Повторить обновление") }
        }
        when {
            loaded == null && error != null -> ErrorStateView(error, { retry++ })
            loaded == null -> LoadingStateView("Поиск похожих…")
            else -> key(filters, revision) {
                LazyVerticalGrid(
                    columns = GridCells.Adaptive(440.dp), contentPadding = PaddingValues(12.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    loaded.warning?.let { warning ->
                        item(span = { GridItemSpan(maxLineSpan) }) {
                            Text(warning, color = LocalSemanticColors.current.warning)
                        }
                    }
                    if (loaded.pairs.isEmpty() && !reconciling) item(span = { GridItemSpan(maxLineSpan) }) {
                        EmptyStateView("Пары не найдены", Icons.Rounded.CheckCircle, actionLabel = "Изменить условия",
                            onAction = { settings = true })
                    }
                    items(loaded.pairs, key = { it.key }) { pair ->
                        PairCard(appState, pair, filters.xy, !saving && !reconciling,
                            { editing = pair }, { removing = RemoveRequest(pair) }, { labeling = LabelChange(pair, it) })
                    }
                    if (!reconciling && loaded.page < loaded.pages) item(span = { GridItemSpan(maxLineSpan) }) {
                        if (error != null) ErrorStateView(error, { retry++ })
                        else {
                            LaunchedEffect(loaded.page) { requested = loaded.page + 1 }
                            Box(Modifier.fillMaxWidth().padding(12.dp), contentAlignment = Alignment.Center) {
                                CircularProgressIndicator(Modifier.size(24.dp))
                            }
                        }
                    }
                }
            }
        }
    }
    if (settings) SimilarSettings(filters, appState.hasXY, embeddings, { settings = false }) {
        settings = false
        change(it)
    }
    editing?.let { pair ->
        PairEditDialog(pair, loaded?.axes ?: appState.axes, saving, saveError, { editing = null },
            onSave = { updated ->
                save("Оценки сохранены") {
                    client.postUnit("/api/rating-edit", pair.edits(updated), appState.auditQuery())
                    report = report?.updated(filters, updated)
                }
            },
            onRemove = { kept -> removing = RemoveRequest(pair, kept) })
    }
    removing?.let { request ->
        val pair = request.pair
        AlertDialog(
            onDismissRequest = { if (!saving) removing = null },
            title = { Text("Убрать оценку #${pair.target?.id}?") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    request.kept?.let {
                        Text("Для #${it.id} сохранятся X ${it.x} и Y ${it.y}. Отмена восстановит обе оценки.")
                    }
                    Text("Будут удалены все оценки с этим MD5 (${pair.affected}). Файл останется в Monbooru.")
                    saveError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                }
            },
            confirmButton = {
                TextButton(enabled = !saving, onClick = {
                    save("Оценка удалена") {
                        val path = if (request.kept == null) "/api/similar/remove-smaller" else "/api/similar/save-and-remove"
                        val result = client.post<Removal, JsonObject>(path, pair.removal(request.kept), appState.auditQuery())
                        undo.add(result)
                        if (undo.size > 50) undo.removeAt(0)
                        report = report?.updated(filters, listOfNotNull(request.kept), pair.target)
                    }
                }) { Text(if (request.kept == null) "Удалить" else "Сохранить и удалить",
                    color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = { TextButton({ removing = null }, enabled = !saving) { Text("Отмена") } },
        )
    }
    labeling?.let { changeLabels ->
        val (pair, action) = changeLabels
        AlertDialog(
            onDismissRequest = { if (!saving) labeling = null },
            title = { Text("${action.title}?") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    for ((image, approve) in listOf(pair.left to action.left, pair.right to action.right)) {
                        Text("${image.gallery} #${image.id} → " + if (approve) "meta:import" else "meta:no_import")
                        if (image.gallery == "streaming") {
                            if (approve) Text("После проверки копии в default исходник в streaming будет удалён.",
                                color = MaterialTheme.colorScheme.error)
                            else Text("Файл останется в streaming. Копия в default, если есть, тоже получит meta:no_import.")
                        }
                    }
                    Text("Восстановление оценок не отменяет изменения меток.")
                    saveError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                }
            },
            confirmButton = {
                TextButton(enabled = !saving, onClick = {
                    save("Метки сохранены") {
                        val reply = client.post<LabelReply, JsonObject>(
                            "/api/similar/recommendation-labels", changeLabels.body(), appState.auditQuery())
                        report = report?.updated(filters, reply.entries)
                        if (nonce != appState.sfwNonce || appState.selectedSection != AppSection.SIMILAR) return@save
                        val selected = appState.inspectedImage ?: return@save
                        val changed = reply.entries.firstOrNull {
                            it.inspection(appState.sfw).identity == selected.identity
                        } ?: return@save
                        if (changed.label == 1 && selected.gallery == "streaming") appState.clearInspector()
                        else appState.inspect(selected.copy(label = changed.label), openPanel = false)
                    }
                }) { Text("Подтвердить") }
            },
            dismissButton = { TextButton({ labeling = null }, enabled = !saving) { Text("Отмена") } },
        )
    }
}

@Composable
private fun PairEditDialog(
    pair: SimilarPair, axes: Axes, saving: Boolean, failure: String?, dismiss: () -> Unit,
    onSave: (List<SimilarImage>) -> Unit, onRemove: (SimilarImage) -> Unit,
) {
    val originals = listOf(pair.left, pair.right)
    val xs = remember(pair) { mutableStateListOf(pair.left.x.toString(), pair.right.x.toString()) }
    val ys = remember(pair) { mutableStateListOf(pair.left.y.toString(), pair.right.y.toString()) }
    val updated = originals.mapIndexed { i, image -> image.copy(x = xs[i].auditCoordinate(), y = ys[i].auditCoordinate()) }
    val valid = updated.all { it.x != null && it.y != null }
    AlertDialog(
        onDismissRequest = { if (!saving) dismiss() },
        title = { Text("Оценки пары") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("${axes.styleAxisTitle} · ${axes.qualityAxisTitle} (−10…10)")
                originals.forEachIndexed { i, image ->
                    Text((if (i == 0) "Слева" else "Справа") + " #${image.id}" +
                        if (i == pair.smaller) " · Меньше" else "")
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(xs[i], { xs[i] = it }, Modifier.weight(1f), label = { Text("X") },
                            enabled = !saving, singleLine = true, isError = updated[i].x == null)
                        OutlinedTextField(ys[i], { ys[i] = it }, Modifier.weight(1f), label = { Text("Y") },
                            enabled = !saving, singleLine = true, isError = updated[i].y == null)
                    }
                }
                pair.smaller?.let { smaller ->
                    val kept = updated[1 - smaller]
                    val changedSmaller = updated[smaller] != originals[smaller]
                    TextButton({ onRemove(kept) }, enabled = !saving && valid && !changedSmaller &&
                        kept != originals[1 - smaller]) {
                        Text("Сохранить #${kept.id} и удалить меньшее")
                    }
                    if (changedSmaller) Text("Для удаления измените только оценку большего изображения.",
                        style = MaterialTheme.typography.bodySmall)
                }
                failure?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            }
        },
        confirmButton = {
            TextButton({ onSave(updated) }, enabled = !saving && valid && originals != updated) { Text("Сохранить") }
        },
        dismissButton = { TextButton(dismiss, enabled = !saving) { Text("Отмена") } },
    )
}

@Composable
private fun PairCard(
    appState: AppState, pair: SimilarPair, xy: Boolean, enabled: Boolean, edit: () -> Unit, remove: () -> Unit,
    label: (LabelAction) -> Unit,
) {
    Card {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                pair.gap?.let { MetricPill("Δ ${it.auditNumber()}", tint = LocalSemanticColors.current.warning) }
                pair.similarity?.let { MetricPill("Сходство ${(100 * it).auditNumber()} %") }
                pair.bits?.let { MetricPill("pHash · $it бит") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                listOf(pair.left, pair.right).forEachIndexed { index, image ->
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        val path = if (image.gallery == null) "/api/map/thumbnail/${image.path}"
                            else "/api/import-outliers/thumbnail/${image.suffix}"
                        RemoteImage(appState, path, "Подробности #${image.id}",
                            Modifier.fillMaxWidth().height(172.dp).clip(MaterialTheme.shapes.medium)
                                .clickable { appState.inspect(image.inspection(appState.sfw)) })
                        Text("#${image.id}" + if (index == pair.smaller) " · Меньше" else "",
                            style = MaterialTheme.typography.titleSmall)
                        if (image.x != null && image.y != null) {
                            Text("X ${image.x.auditNumber()} · Y ${image.y.auditNumber()}",
                                style = MaterialTheme.typography.bodySmall)
                            val size = image.size
                            val context = LocalContext.current
                            val bytes = size?.bytes?.let { " · " + Formatter.formatShortFileSize(context, it) }.orEmpty()
                            Text(if (size == null) "Размер неизвестен" else "${size.width}×${size.height}$bytes",
                                style = MaterialTheme.typography.bodySmall)
                        } else {
                            Text(image.gallery.orEmpty(), style = MaterialTheme.typography.bodySmall)
                            MetricPill(if (image.label == 1) "Импорт" else "Отклонено", monospaced = false,
                                tint = if (image.label == 1) LocalSemanticColors.current.positive else LocalSemanticColors.current.negative)
                        }
                    }
                }
            }
            if (xy) FlowRow {
                TextButton(edit, enabled = enabled) {
                    Icon(Icons.Rounded.Edit, null, Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("Изменить X/Y")
                }
                if (pair.target == null) Text("Нельзя определить меньшее изображение.",
                    style = MaterialTheme.typography.bodySmall)
                else TextButton(remove, enabled = enabled, colors = ButtonDefaults.textButtonColors(
                    contentColor = MaterialTheme.colorScheme.error)) {
                    Icon(Icons.Rounded.DeleteOutline, null)
                    Spacer(Modifier.width(6.dp))
                    Text("Удалить меньшее")
                }
            } else FlowRow {
                LabelAction.entries.forEach { action ->
                    TextButton({ label(action) }, enabled = enabled) {
                        Text(action.title, color = if (action == LabelAction.REJECT) MaterialTheme.colorScheme.error
                            else LocalContentColor.current)
                    }
                }
            }
        }
    }
}

@Composable
private fun SimilarSettings(
    filters: SimilarFilters, hasXY: Boolean, embeddings: Boolean, dismiss: () -> Unit, apply: (SimilarFilters) -> Unit,
) {
    var draft by remember { mutableStateOf(filters) }
    var bits by remember { mutableStateOf(filters.bits.toString()) }
    var similarity by remember { mutableStateOf(filters.similarity.toString()) }
    var gap by remember { mutableStateOf(filters.gap.toString()) }
    val maxBits = bits.toIntOrNull()?.takeIf { it in 0..64 }
    val minSimilarity = similarity.replace(',', '.').toDoubleOrNull()?.takeIf { it in -100.0..100.0 }
    val minGap = gap.replace(',', '.').toDoubleOrNull()?.takeIf { it in 0.0..29.0 }
    AlertDialog(
        onDismissRequest = dismiss,
        title = { Text("Условия поиска") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                if (hasXY) SegmentedOptionBar(listOf("xy", "recommender"), draft.mode,
                    { if (it == "xy") "Оценки X/Y" else "Импорт" }, { draft = draft.copy(mode = it) })
                if (embeddings) SegmentedOptionBar(listOf("phash", "embedding"), draft.metric,
                    { if (it == "phash") "pHash" else "Эмбеддинги" }, { draft = draft.copy(metric = it) })
                if (draft.phash) OutlinedTextField(bits, { bits = it }, singleLine = true, isError = maxBits == null,
                    label = { Text("Отличий в битах (0–64)") })
                else OutlinedTextField(similarity, { similarity = it }, singleLine = true, isError = minSimilarity == null,
                    label = { Text("Сходство от (−100…100 %)") })
                if (draft.xy) {
                    AuditAxisPicker(draft.axis) { draft = draft.copy(axis = it) }
                    OutlinedTextField(gap, { gap = it }, singleLine = true, isError = minGap == null,
                        label = { Text("Разница от (0–29)") })
                }
            }
        },
        confirmButton = {
            TextButton(
                enabled = (!draft.xy || minGap != null) && (if (draft.phash) maxBits != null else minSimilarity != null),
                onClick = { apply(draft.copy(bits = maxBits ?: draft.bits, similarity = minSimilarity ?: draft.similarity,
                    gap = minGap ?: draft.gap)) },
            ) { Text("Применить") }
        },
        dismissButton = { TextButton(dismiss) { Text("Отмена") } },
    )
}
