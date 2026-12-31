package dev.ivabus.monlearner.ui.shell

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.FactCheck
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.rounded.ViewSidebar
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.AppWorkspace
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.ServerStatus
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.SegmentedOptionBar
import dev.ivabus.monlearner.ui.components.ToastOverlay
import dev.ivabus.monlearner.ui.inspector.ImageInspectorPanel
import dev.ivabus.monlearner.ui.screens.arena.ArenaBattleScreen
import dev.ivabus.monlearner.ui.screens.arena.ArenaChainsScreen
import dev.ivabus.monlearner.ui.screens.arena.ArenaLeaderboardScreen
import dev.ivabus.monlearner.ui.screens.arena.ArenaVariantsScreen
import dev.ivabus.monlearner.ui.screens.audit.AnnotationScreen
import dev.ivabus.monlearner.ui.screens.audit.ImportOutliersScreen
import dev.ivabus.monlearner.ui.screens.audit.OutliersScreen
import dev.ivabus.monlearner.ui.screens.audit.SimilarScreen
import dev.ivabus.monlearner.ui.screens.collection.AxisScreen
import dev.ivabus.monlearner.ui.screens.collection.MapConceptsScreen
import dev.ivabus.monlearner.ui.screens.collection.ViewerScreen
import dev.ivabus.monlearner.ui.screens.dashboard.DashboardScreen
import dev.ivabus.monlearner.ui.screens.inbox.ImportReviewScreen
import dev.ivabus.monlearner.ui.screens.inbox.UrlFeedScreen
import dev.ivabus.monlearner.ui.screens.models.InferenceScreen
import dev.ivabus.monlearner.ui.screens.models.TrainingScreen
import dev.ivabus.monlearner.ui.screens.settings.ConnectionIndicator
import dev.ivabus.monlearner.ui.screens.settings.SettingsScreen
import dev.ivabus.monlearner.ui.screens.settings.activeModelTitle
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

private val phoneTabs = AppWorkspace.primaryWorkspaces + AppWorkspace.COLLECTION
private val moreWorkspaces = listOf(AppWorkspace.AUDIT, AppWorkspace.MODELS)

private val AppWorkspace.icon: ImageVector
    get() = when (this) {
        AppWorkspace.DASHBOARD -> Icons.Rounded.BarChart
        AppWorkspace.ARENA -> Icons.Rounded.EmojiEvents
        AppWorkspace.INBOX -> Icons.Rounded.Inbox
        AppWorkspace.COLLECTION -> Icons.Rounded.GridView
        AppWorkspace.AUDIT -> Icons.AutoMirrored.Rounded.FactCheck
        AppWorkspace.MODELS -> Icons.Rounded.Memory
    }

@Composable
fun AppShellScreen(appState: AppState) {
    var settings by rememberSaveable { mutableStateOf(false) }
    val openSettings = { settings = true }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val context = androidx.compose.ui.platform.LocalContext.current
    val scope = rememberCoroutineScope()
    var sfwRetry by remember(lifecycle, appState) { mutableStateOf<Job?>(null) }

    SideEffect {
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.TIRAMISU) {
            (context as? android.app.Activity)?.setRecentsScreenshotEnabled(appState.sfw)
        }
    }

    fun retrySfw() {
        if (sfwRetry != null) return
        val job = scope.launch { appState.reconcileSfwOnResume() }
        sfwRetry = job
        job.invokeOnCompletion { sfwRetry = null }
    }

    LaunchedEffect(Unit) { appState.initializeAndBootstrap() }
    DisposableEffect(lifecycle, appState) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_PAUSE -> {
                    sfwRetry?.cancel()
                    appState.onAppBackgrounded()
                }
                Lifecycle.Event.ON_STOP -> appState.onAppBackgrounded()
                else -> Unit
            }
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            sfwRetry?.cancel()
        }
    }
    LaunchedEffect(lifecycle, appState) {
        lifecycle.repeatOnLifecycle(Lifecycle.State.RESUMED) {
            appState.reconcileSfwOnResume()
            while (isActive) {
                delay(15_000L)
                appState.refreshSfwIfConnected()
            }
        }
    }

    // Restoring preferences on cold start can override the section selected by ACTION_SEND.
    // The destination owns the input and clears it after consumption.
    LaunchedEffect(appState.isInitialized, appState.pendingInferenceUri, appState.pendingUrlFeedInput) {
        if (!appState.isInitialized) return@LaunchedEffect
        val target = when {
            appState.pendingInferenceUri != null -> AppSection.INFERENCE
            appState.pendingUrlFeedInput != null -> AppSection.URL_FEED
            else -> return@LaunchedEffect
        }
        settings = false
        appState.selectSection(target)
    }

    BoxWithConstraints(Modifier.fillMaxSize()) {
        val wide = maxWidth >= 840.dp
        val sidebar = maxWidth >= 1080.dp
        val landscape = !wide && maxHeight < 500.dp
        val connected = appState.serverStatus == ServerStatus.Connected
        val curtain = connected && appState.sfwReconcilePending
        val more = !wide && appState.showingMoreRoot
        val inspector = connected && appState.showInspector && !appState.suppressInspector
        val sheet = !curtain && !wide && inspector && appState.inspectedImage != null
        LaunchedEffect(wide) {
            if (wide) appState.setMoreRootVisible(false)
        }
        BackHandler(
            enabled = connected && !wide && !more && appState.selectedWorkspace in moreWorkspaces &&
                !settings && !sheet && !curtain,
        ) { appState.setMoreRootVisible(true) }

        Row(Modifier.fillMaxSize().systemBarsPadding().displayCutoutPadding()) {
            if (wide) {
                WorkspaceSidebar(appState, sidebar, openSettings)
                VerticalDivider()
            }
            Box(Modifier.weight(1f).fillMaxHeight()) {
                if (connected) {
                    Scaffold(
                        topBar = { ShellTopBar(appState, wide, landscape, more, openSettings) },
                        bottomBar = {
                            if (!wide && !landscape) PhoneNavigation(appState)
                        },
                    ) { padding ->
                        Box(Modifier.fillMaxSize().padding(padding).consumeWindowInsets(padding)) {
                            if (more) MoreScreen(appState, openSettings)
                            else ActiveScreen(appState)
                        }
                    }
                } else {
                    ConnectionScreen(appState, openSettings)
                }
            }
            if (wide && inspector) {
                VerticalDivider()
                Box(Modifier.width(320.dp).fillMaxHeight()) { ImageInspectorPanel(appState) }
            }
        }
        if (!sheet && !settings && !curtain) ToastOverlay(appState.toast, Modifier.statusBarsPadding())
        if (sheet && !settings) {
            val dismiss = { appState.setInspectorVisible(false) }
            ModalBottomSheet(
                onDismissRequest = dismiss,
                sheetMaxWidth = 800.dp,
                sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = false),
                properties = ModalBottomSheetProperties(shouldDismissOnBackPress = false),
            ) {
                BackHandler {
                    if (appState.inspectorHistory.isNotEmpty()) appState.popInspector() else dismiss()
                }
                Box(Modifier.fillMaxSize()) {
                    ImageInspectorPanel(appState, isSheet = true, onDismiss = dismiss)
                    ToastOverlay(appState.toast)
                }
            }
        }
        // A separate window also covers the full-screen viewer and other screen dialogs.
        val showSettings = settings && appState.isInitialized
        if (curtain || showSettings) {
            Dialog(
                onDismissRequest = { settings = false },
                properties = DialogProperties(
                    dismissOnBackPress = showSettings,
                    dismissOnClickOutside = showSettings,
                    usePlatformDefaultWidth = false,
                    decorFitsSystemWindows = false,
                ),
            ) {
                if (showSettings) {
                    SettingsScreen(appState, onDismiss = { settings = false })
                } else {
                    SfwCurtain(
                        error = if (sfwRetry == null) appState.sfwReconcileError else null,
                        retry = { retrySfw() },
                        openSettings = openSettings,
                    )
                }
            }
        }
    }
}

@Composable
private fun SfwCurtain(error: String?, retry: () -> Unit, openSettings: () -> Unit) {
    Surface(Modifier.fillMaxSize()) {
        Box(
            Modifier.fillMaxSize().systemBarsPadding().displayCutoutPadding()
                .verticalScroll(rememberScrollState()).padding(24.dp),
            contentAlignment = Alignment.Center,
        ) {
            Card(Modifier.widthIn(max = 420.dp)) {
                Column(
                    Modifier.padding(24.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    if (error == null) {
                        CircularProgressIndicator()
                        Text("Проверка режима SFW…", textAlign = TextAlign.Center)
                    } else {
                        Text(error, color = MaterialTheme.colorScheme.error, textAlign = TextAlign.Center)
                        Button(onClick = retry) { Text("Повторить проверку") }
                        OutlinedButton(onClick = openSettings) { Text("Настройки") }
                    }
                }
            }
        }
    }
}

@Composable
private fun ActiveScreen(appState: AppState) {
    when (appState.selectedSection) {
        AppSection.DASHBOARD -> DashboardScreen(appState)
        AppSection.ARENA -> when (appState.arenaTab) {
            ArenaSubTab.BATTLE -> ArenaBattleScreen(appState)
            ArenaSubTab.LEADERBOARD -> ArenaLeaderboardScreen(appState)
            ArenaSubTab.CHAINS -> ArenaChainsScreen(appState)
            ArenaSubTab.VARIANTS -> ArenaVariantsScreen(appState)
        }
        AppSection.IMPORT_REVIEW -> ImportReviewScreen(appState)
        AppSection.URL_FEED -> UrlFeedScreen(appState)
        AppSection.VIEWER -> ViewerScreen(appState)
        AppSection.MAP -> MapConceptsScreen(appState)
        AppSection.AXIS_VIEW -> AxisScreen(appState)
        AppSection.SIMILAR -> SimilarScreen(appState)
        AppSection.IMPORT_OUTLIERS -> ImportOutliersScreen(appState)
        AppSection.OUTLIERS -> OutliersScreen(appState)
        AppSection.ANNOTATION -> AnnotationScreen(appState)
        AppSection.INFERENCE -> InferenceScreen(appState)
        AppSection.TRAINING -> TrainingScreen(appState)
    }
}

@Composable
private fun PhoneNavigation(appState: AppState) {
    val more = appState.showingMoreRoot || appState.selectedWorkspace in moreWorkspaces
    NavigationBar {
        phoneTabs.forEach { workspace ->
            NavigationBarItem(
                selected = !more && appState.selectedWorkspace == workspace,
                onClick = { appState.selectWorkspace(workspace) },
                icon = { Icon(workspace.icon, null) },
                label = {
                    Text(
                        workspace.title, maxLines = 1, overflow = TextOverflow.Ellipsis,
                        style = MaterialTheme.typography.labelSmall,
                    )
                },
            )
        }
        NavigationBarItem(
            selected = more,
            onClick = { appState.setMoreRootVisible(true) },
            icon = { Icon(Icons.Rounded.MoreHoriz, null) },
            label = { Text("Ещё", style = MaterialTheme.typography.labelSmall) },
        )
    }
}

@Composable
private fun MoreScreen(appState: AppState, openSettings: () -> Unit) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        moreWorkspaces.forEach { workspace ->
            ListItem(
                headlineContent = { Text(workspace.title) },
                supportingContent = {
                    val sections = workspace.sections(appState.hasXY).filter { it != AppSection.OUTLIERS }
                    Text(sections.joinToString(" · ") { it.subTabTitle })
                },
                leadingContent = { Icon(workspace.icon, null) },
                trailingContent = { Icon(Icons.AutoMirrored.Rounded.KeyboardArrowRight, null) },
                modifier = Modifier.clickable { appState.selectWorkspace(workspace) },
            )
        }
        HorizontalDivider(Modifier.padding(horizontal = 16.dp))
        ListItem(
            headlineContent = { Text("Настройки") },
            leadingContent = { Icon(Icons.Rounded.Settings, null) },
            modifier = Modifier.clickable(onClick = openSettings),
        )
    }
}

@Composable
private fun ShellTopBar(
    appState: AppState,
    wide: Boolean,
    landscape: Boolean,
    more: Boolean,
    openSettings: () -> Unit,
) {
    val backToMore = !wide && !more && appState.selectedWorkspace in moreWorkspaces
    if (landscape) {
        Row(
            Modifier.fillMaxWidth().height(48.dp).padding(horizontal = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            WorkspaceMenu(appState, openSettings)
            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                if (more) Text("Ещё", style = MaterialTheme.typography.titleMedium)
                else SectionPicker(appState, phone = false)
            }
            ShellActions(appState, wide)
        }
    } else {
        TopAppBar(
            navigationIcon = {
                if (backToMore) {
                    IconButton(onClick = { appState.setMoreRootVisible(true) }) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, "Назад к списку «Ещё»")
                    }
                }
            },
            title = {
                if (more) Text("Ещё") else SectionPicker(appState, phone = !wide)
            },
            actions = {
                ShellActions(appState, wide)
                if (more) {
                    IconButton(onClick = openSettings) { Icon(Icons.Rounded.Settings, "Настройки") }
                }
            },
        )
    }
}

@Composable
private fun ShellActions(appState: AppState, wide: Boolean) {
    val scope = LocalLifecycleOwner.current.lifecycleScope
    val haptics = LocalHapticFeedback.current
    val enabled = appState.sfw
    IconToggleButton(
        checked = enabled,
        enabled = !appState.isTogglingSfw,
        onCheckedChange = {
            haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
            scope.launch { appState.toggleSfw() }
        },
    ) {
        when {
            appState.isTogglingSfw -> CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
            enabled -> Icon(
                Icons.Rounded.VerifiedUser, "Отключить SFW на всех устройствах",
                tint = LocalSemanticColors.current.positive,
            )
            else -> Icon(Icons.Rounded.Shield, "Включить SFW на всех устройствах")
        }
    }
    if (wide || appState.inspectedImage != null) {
        val visible = appState.showInspector && !appState.suppressInspector
        IconToggleButton(
            checked = visible,
            enabled = !appState.suppressInspector && !appState.isTogglingSfw,
            onCheckedChange = { appState.setInspectorVisible(it) },
        ) {
            Icon(Icons.AutoMirrored.Rounded.ViewSidebar, if (visible) "Скрыть инспектор" else "Показать инспектор")
        }
    }
}

@Composable
private fun WorkspaceMenu(appState: AppState, openSettings: () -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        IconButton(onClick = { expanded = true }) { Icon(Icons.Rounded.Menu, "Перейти в раздел") }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            AppWorkspace.entries.forEach { workspace ->
                DropdownMenuItem(
                    text = { Text(workspace.title) },
                    leadingIcon = { Icon(workspace.icon, null) },
                    trailingIcon = {
                        if (!appState.showingMoreRoot && appState.selectedWorkspace == workspace) {
                            Icon(Icons.Rounded.Check, "Выбрано")
                        }
                    },
                    onClick = {
                        expanded = false
                        appState.selectWorkspace(workspace)
                    },
                )
            }
            HorizontalDivider()
            DropdownMenuItem(
                text = { Text("Настройки") },
                leadingIcon = { Icon(Icons.Rounded.Settings, null) },
                onClick = {
                    expanded = false
                    openSettings()
                },
            )
        }
    }
}

@Composable
private fun SectionPicker(appState: AppState, phone: Boolean) {
    val workspace = appState.selectedWorkspace
    val sections = workspace.sections(appState.hasXY)
    when {
        workspace == AppWorkspace.ARENA -> SectionOptions(
            workspace, phone, ArenaSubTab.entries, appState.arenaTab, { it.title },
        ) { appState.selectArenaTab(it) }
        sections.size > 1 -> SectionOptions(
            workspace, phone, sections, appState.selectedSection,
            { if (it == AppSection.IMPORT_OUTLIERS && appState.hasXY) "Выбросы Z" else it.subTabTitle },
        ) { appState.selectSection(it) }
        else -> Text(workspace.title, maxLines = 1, style = MaterialTheme.typography.titleLarge)
    }
}

@Composable
private fun <T> SectionOptions(
    workspace: AppWorkspace,
    phone: Boolean,
    options: List<T>,
    selected: T,
    label: (T) -> String,
    select: (T) -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    val choose: (T) -> Unit = {
        if (it != selected) {
            haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
            select(it)
        }
    }
    var expanded by remember(workspace) { mutableStateOf(false) }
    BoxWithConstraints {
        val fontScale = LocalDensity.current.fontScale
        val required = (options.sumOf { label(it).length } * 7 * fontScale + options.size * 24).dp
        when {
            !phone -> SegmentedOptionBar(
                options, selected, label, choose,
                modifier = Modifier.horizontalScroll(rememberScrollState()),
            )
            options.size == 2 && maxWidth >= required + (workspace.title.length * 10 * fontScale + 12).dp -> {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(workspace.title, style = MaterialTheme.typography.titleMedium)
                    SegmentedOptionBar(options, selected, label, choose)
                }
            }
            else -> {
                Row(
                    Modifier.heightIn(min = 48.dp).clickable { expanded = true },
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f, fill = false)) {
                        Text(
                            workspace.title, style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1,
                        )
                        Text(
                            label(selected), style = MaterialTheme.typography.titleMedium,
                            maxLines = 1, overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Icon(Icons.Rounded.ArrowDropDown, "Выбрать раздел")
                }
                DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                    options.forEach { option ->
                        DropdownMenuItem(
                            text = { Text(label(option)) },
                            trailingIcon = { if (selected == option) Icon(Icons.Rounded.Check, "Выбрано") },
                            onClick = {
                                expanded = false
                                choose(option)
                            },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun WorkspaceSidebar(appState: AppState, expanded: Boolean, openSettings: () -> Unit) {
    val status = appState.serverStatus
    val config = appState.config
    val width = if (expanded) 220.dp else 80.dp
    Surface(Modifier.width(width).fillMaxHeight(), color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Column(
                Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()).padding(vertical = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                WorkspaceGroup(appState, "Работа", AppWorkspace.primaryWorkspaces, expanded)
                WorkspaceGroup(appState, "Исследование", AppWorkspace.exploreWorkspaces, expanded)
            }
            HorizontalDivider()
            Column(
                Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
                horizontalAlignment = if (expanded) Alignment.Start else Alignment.CenterHorizontally,
            ) {
                ConnectionIndicator(status, compact = !expanded)
                if (config != null && status == ServerStatus.Connected) {
                    val revision = config.activeImport?.revision?.ifBlank { null } ?: config.modelRevision
                    val title = config.activeModelTitle()
                    Row(
                        Modifier.fillMaxWidth().heightIn(min = 48.dp)
                            .clickable { appState.selectSection(AppSection.TRAINING) },
                        horizontalArrangement = if (expanded) Arrangement.spacedBy(10.dp) else Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Icon(Icons.Rounded.Memory, "Открыть обучение моделей · $title")
                        if (expanded) {
                            Column {
                                Text(title, style = MaterialTheme.typography.labelLarge)
                                if (!revision.isNullOrBlank()) {
                                    Text(
                                        revision.take(8), fontFamily = FontFamily.Monospace,
                                        style = MaterialTheme.typography.bodySmall,
                                    )
                                }
                            }
                        }
                    }
                }
                TextButton(
                    onClick = openSettings, enabled = appState.isInitialized,
                    contentPadding = PaddingValues(horizontal = 6.dp),
                ) {
                    Icon(Icons.Rounded.Settings, if (expanded) null else "Настройки")
                    if (expanded) {
                        Spacer(Modifier.width(8.dp))
                        Text("Настройки")
                    }
                }
            }
        }
    }
}

@Composable
private fun WorkspaceGroup(
    appState: AppState,
    title: String,
    workspaces: List<AppWorkspace>,
    expanded: Boolean,
) {
    if (expanded) {
        Text(
            title, Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 12.dp),
            style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    } else if (workspaces == AppWorkspace.exploreWorkspaces) {
        HorizontalDivider(Modifier.padding(horizontal = 16.dp, vertical = 8.dp))
    }
    workspaces.forEach { workspace ->
        val selected = appState.selectedWorkspace == workspace
        val select = { appState.selectWorkspace(workspace) }
        if (expanded) {
            NavigationDrawerItem(
                label = { Text(workspace.title) }, icon = { Icon(workspace.icon, null) },
                selected = selected, onClick = select, modifier = Modifier.padding(horizontal = 8.dp),
            )
        } else {
            NavigationRailItem(
                selected = selected, onClick = select,
                icon = { Icon(workspace.icon, null) },
                label = {
                    Text(
                        workspace.title, style = MaterialTheme.typography.labelSmall,
                        maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                },
            )
        }
    }
}

@Composable
private fun ConnectionScreen(appState: AppState, openSettings: () -> Unit) {
    val status = appState.serverStatus
    // The connection screen leaves composition before bootstrap finishes loading the model.
    val scope = LocalLifecycleOwner.current.lifecycleScope
    // Saving the connection preferences suspends before AppState switches to Starting.
    var retryPending by remember { mutableStateOf(false) }
    val starting = !appState.isInitialized || status == ServerStatus.Starting || retryPending
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(14.dp, Alignment.CenterVertically),
    ) {
        if (starting) {
            CircularProgressIndicator()
            Text("Подключение к MonLearner…", textAlign = TextAlign.Center)
        } else {
            val (title, message) = when (status) {
                is ServerStatus.AuthorizationFailed -> "Ошибка авторизации" to
                    "Сервер отклонил запрос (HTTP ${status.status}). Проверьте API-токен в настройках."
                is ServerStatus.Failed -> "Сервер недоступен" to status.message
                else -> "Нет подключения к серверу" to
                    "Проверьте адрес ${appState.serverUrlString}, API-токен и доступность сервера по сети."
            }
            Icon(
                if (status is ServerStatus.AuthorizationFailed) Icons.Rounded.Lock else Icons.Rounded.CloudOff,
                null, Modifier.size(48.dp), MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(title, style = MaterialTheme.typography.titleLarge, textAlign = TextAlign.Center)
            Text(
                message, Modifier.widthIn(max = 440.dp), textAlign = TextAlign.Center,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Button(onClick = {
                if (retryPending) return@Button
                retryPending = true
                scope.launch {
                    try {
                        appState.reconnect()
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        appState.showToast("Не удалось переподключиться", isError = true)
                    } finally {
                        retryPending = false
                    }
                }
            }) { Text("Подключиться") }
        }
        if (appState.isInitialized) {
            OutlinedButton(onClick = openSettings) { Text("Открыть настройки") }
        }
    }
}
