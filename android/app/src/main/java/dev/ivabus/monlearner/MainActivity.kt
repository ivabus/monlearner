package dev.ivabus.monlearner

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.ui.Modifier
import androidx.core.content.IntentCompat
import dev.ivabus.monlearner.ui.shell.AppShellScreen
import dev.ivabus.monlearner.ui.theme.MonLearnerTheme

class MainActivity : ComponentActivity() {
    companion object {
        private const val EXTRA_SHARE_CONSUMED = "dev.ivabus.monlearner.EXTRA_SHARE_CONSUMED"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val appState = (application as MonLearnerApplication).appState
        if (savedInstanceState == null) {
            handleShareIntent(intent, appState)
        }

        setContent {
            MonLearnerTheme(
                themeMode = appState.themeMode,
                dynamicColor = appState.dynamicColor,
            ) {
                Surface(modifier = Modifier.fillMaxSize()) {
                    AppShellScreen(appState = appState)
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val appState = (application as MonLearnerApplication).appState
        handleShareIntent(intent, appState)
    }

    private fun handleShareIntent(intent: Intent?, appState: dev.ivabus.monlearner.core.state.AppState) {
        if (intent?.action != Intent.ACTION_SEND) return
        if (intent.getBooleanExtra(EXTRA_SHARE_CONSUMED, false)) return
        val mime = intent.type.orEmpty()
        when {
            mime.startsWith("image/") -> {
                val uri: Uri? = runCatching {
                    IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                }.getOrNull() ?: runCatching {
                    intent.clipData?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.uri
                }.getOrNull()
                if (uri != null) {
                    intent.putExtra(EXTRA_SHARE_CONSUMED, true)
                    appState.openSharedImageInInference(uri)
                } else {
                    appState.showToast("Не удалось прочитать переданное изображение.", isError = true)
                }
            }
            mime.startsWith("text/") -> {
                val raw = intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString()?.trim().orEmpty()
                val text = extractSharedUrlOrText(raw)
                if (text.isNotEmpty()) {
                    intent.putExtra(EXTRA_SHARE_CONSUMED, true)
                    appState.openSharedUrlInFeed(text)
                }
            }
        }
    }

    private fun extractSharedUrlOrText(raw: String): String {
        if (raw.isEmpty()) return ""
        val match = Regex("""https?://\S+""").find(raw) ?: return raw
        return match.value.trimEnd { it in ".,;:!?)>]}'\"»" }
    }
}
