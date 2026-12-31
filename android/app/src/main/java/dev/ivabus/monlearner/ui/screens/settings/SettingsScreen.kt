package dev.ivabus.monlearner.ui.screens.settings

import android.os.Build
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.lifecycleScope
import dev.ivabus.monlearner.core.model.ModelConfig
import dev.ivabus.monlearner.core.model.ServerStatus
import dev.ivabus.monlearner.core.model.ThemeMode
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.SegmentedOptionBar
import dev.ivabus.monlearner.ui.components.ToastOverlay
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch

@Composable
fun SettingsScreen(appState: AppState, onDismiss: (() -> Unit)? = null) {
    val haptics = LocalHapticFeedback.current
    Box(Modifier.fillMaxSize()) {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = { Text("Настройки") },
                    navigationIcon = {
                        if (onDismiss != null) {
                            IconButton(onClick = onDismiss) {
                                Icon(Icons.Rounded.Close, "Закрыть настройки")
                            }
                        }
                    },
                )
            },
        ) { padding ->
            Column(
                Modifier.fillMaxSize().wrapContentWidth().widthIn(max = 640.dp).fillMaxWidth()
                    .padding(padding).consumeWindowInsets(padding).imePadding()
                    .verticalScroll(rememberScrollState()).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                SettingsGroup("Сервер MonLearner") {
                    ServerFields(appState, onDismiss)
                }
                SettingsGroup("Оформление") {
                    SegmentedOptionBar(
                        options = ThemeMode.entries,
                        selected = appState.themeMode,
                        labelOf = { it.title },
                        onSelect = {
                            if (it != appState.themeMode) {
                                haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                                appState.updateThemeMode(it)
                            }
                        },
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                    )
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        Row(
                            Modifier.fillMaxWidth().toggleable(
                                value = appState.dynamicColor,
                                role = Role.Switch,
                                onValueChange = { appState.updateDynamicColor(it) },
                            ),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text("Цвета системы (Material You)", Modifier.weight(1f))
                            Switch(checked = appState.dynamicColor, onCheckedChange = null)
                        }
                    }
                }
                SettingsGroup("Кэш изображений") {
                    val client = appState.client
                    var clearing by remember(appState, client) {
                        appState.getOrPutClientSession("settings.clearingImageCache") { mutableStateOf(false) }
                    }
                    Text("Лимит в памяти", style = MaterialTheme.typography.bodyMedium)
                    SegmentedOptionBar(
                        options = (listOf(128, 256, 512) + appState.imageCacheLimitMb).distinct().sorted(),
                        selected = appState.imageCacheLimitMb,
                        labelOf = { "$it МБ" },
                        onSelect = {
                            if (it != appState.imageCacheLimitMb) {
                                haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                                appState.updateImageCacheLimit(it)
                            }
                        },
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                    )
                    TextButton(
                        enabled = !clearing,
                        onClick = {
                            if (clearing) return@TextButton
                            clearing = true
                            appState.backgroundScope.launch {
                                try {
                                    appState.purgeImageCacheAndAwait()
                                    if (client !== appState.client) return@launch
                                    haptics.performHapticFeedback(HapticFeedbackType.Confirm)
                                    appState.showToast("Кэш изображений очищен")
                                } catch (e: CancellationException) {
                                    throw e
                                } catch (_: Exception) {
                                    if (client === appState.client) {
                                        appState.showToast("Не удалось очистить кэш изображений", isError = true)
                                    }
                                } finally {
                                    clearing = false
                                }
                            }
                        },
                        colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                    ) {
                        Icon(Icons.Rounded.DeleteOutline, null)
                        Spacer(Modifier.width(8.dp))
                        Text(if (clearing) "Очистка кэша…" else "Очистить кэш")
                    }
                }
                SettingsGroup("Подключение и модель") {
                    ConnectionIndicator(appState.serverStatus)
                    Text(appState.serverUrlString, style = MaterialTheme.typography.bodyMedium)
                    val config = appState.config
                    if (config != null && appState.serverStatus == ServerStatus.Connected) {
                        HorizontalDivider()
                        Text(config.activeModelTitle(), style = MaterialTheme.typography.titleSmall)
                        val revision = config.activeImport?.revision?.ifBlank { null } ?: config.modelRevision
                        if (!revision.isNullOrBlank()) Text("Версия · ${revision.take(12)}")
                        config.activeXy?.revision?.takeIf { it.isNotBlank() }?.let {
                            Text("X/Y · ${it.take(12)}")
                        }
                        config.encoderName?.takeIf { it.isNotBlank() }?.let { Text(it) }
                    }
                }
            }
        }
        ToastOverlay(appState.toast, Modifier.statusBarsPadding())
    }
}

@Composable
private fun SettingsGroup(title: String, content: @Composable ColumnScope.() -> Unit) {
    Card(Modifier.fillMaxWidth()) {
        Column(
            Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            content()
        }
    }
}

@Composable
private fun ServerFields(appState: AppState, onDismiss: (() -> Unit)?) {
    // Keep the credentials out of saved instance state.
    var urlDraft by remember(appState.serverUrlString, appState.apiToken) { mutableStateOf(appState.serverUrlString) }
    var tokenDraft by remember(appState.serverUrlString, appState.apiToken) { mutableStateOf(appState.apiToken) }
    var reveal by remember { mutableStateOf(false) }
    var tokenCleared by remember { mutableStateOf(false) }
    LifecycleResumeEffect(Unit) {
        onPauseOrDispose { reveal = false }
    }
    val valid = remember(urlDraft) { MonLearnerApiClient.validatedServerUrl(urlDraft) != null }
    val focus = LocalFocusManager.current
    val owner = LocalLifecycleOwner.current
    var applying by remember { mutableStateOf(false) }

    fun applyServer() {
        if (applying || !valid) return
        focus.clearFocus()
        applying = true
        val address = urlDraft
        val token = tokenDraft.trim()
        // The connection must survive closing the settings dialog.
        owner.lifecycleScope.launch {
            try {
                appState.updateServerUrlAndReconnect(address, token, allowSameTokenOnOriginChange = true)
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                appState.showToast("Не удалось сохранить настройки сервера", isError = true)
            } finally {
                applying = false
            }
        }
        onDismiss?.invoke()
    }

    OutlinedTextField(
        value = urlDraft,
        onValueChange = { draft ->
            if (serverOrigin(urlDraft) != serverOrigin(draft)) {
                if (tokenDraft.isNotBlank()) tokenCleared = true
                tokenDraft = ""
                reveal = false
            }
            urlDraft = draft
        },
        label = { Text("Адрес сервера") },
        singleLine = true,
        enabled = !applying,
        isError = !valid,
        supportingText = {
            Text(
                if (!valid) "Укажите полный адрес с http:// или https://"
                else "Например, http://192.168.1.10:8766 или https://monlearner.example.com",
            )
        },
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Next),
        modifier = Modifier.fillMaxWidth(),
    )
    OutlinedTextField(
        value = tokenDraft,
        onValueChange = {
            tokenDraft = it
            tokenCleared = false
        },
        singleLine = true,
        enabled = !applying,
        label = { Text("API-токен") },
        placeholder = { Text("Необязательно") },
        supportingText = {
            Text(
                if (tokenCleared) "Адрес изменился. Если нужен токен, введите его заново без префикса Bearer."
                else "Без префикса Bearer",
            )
        },
        visualTransformation = if (reveal) VisualTransformation.None else PasswordVisualTransformation(),
        trailingIcon = {
            IconButton(onClick = { reveal = !reveal }) {
                Icon(
                    if (reveal) Icons.Rounded.VisibilityOff else Icons.Rounded.Visibility,
                    if (reveal) "Скрыть токен" else "Показать токен",
                )
            }
        },
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password, imeAction = ImeAction.Done),
        keyboardActions = KeyboardActions(onDone = { applyServer() }),
        modifier = Modifier.fillMaxWidth(),
    )
    Button(
        onClick = { applyServer() },
        enabled = valid && !applying,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Text("Применить и переподключиться", textAlign = TextAlign.Center)
    }
}

private fun serverOrigin(address: String): String? =
    MonLearnerApiClient.validatedServerUrl(address)?.let { MonLearnerApiClient.origin(it) }

internal fun ModelConfig.activeModelTitle(): String = when {
    hasRank -> "Rank / Import"
    activeImport?.mode == "regression" -> "Регрессор [−10…+10]"
    activeImport != null -> "Классификатор"
    hasXY -> "Модель X/Y"
    else -> "Нет активной модели"
}

@Composable
internal fun ConnectionIndicator(status: ServerStatus, compact: Boolean = false) {
    val colors = LocalSemanticColors.current
    val (label, tint) = when (status) {
        ServerStatus.Connected -> "Подключено" to colors.positive
        ServerStatus.Starting -> "Подключение…" to colors.warning
        ServerStatus.Disconnected -> "Отключено" to colors.negative
        is ServerStatus.AuthorizationFailed -> "Ошибка авторизации" to colors.negative
        is ServerStatus.Failed -> "Ошибка подключения" to colors.negative
    }
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Surface(
            modifier = Modifier.size(10.dp).semantics { if (compact) contentDescription = label },
            shape = CircleShape, color = tint,
        ) {}
        if (!compact) Text(label, style = MaterialTheme.typography.bodySmall)
    }
}
