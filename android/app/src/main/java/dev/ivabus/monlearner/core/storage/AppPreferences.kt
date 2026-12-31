package dev.ivabus.monlearner.core.storage

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.AppWorkspace
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.ThemeMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.first
import java.nio.charset.StandardCharsets
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

private val Context.monLearnerDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "monlearner_prefs",
)

data class StoredPreferencesSnapshot(
    val serverUrl: String = "http://127.0.0.1:8766",
    val apiToken: String = "",
    val apiTokenOrigin: String? = null,
    val selectedSection: String = AppSection.ARENA.rawValue,
    val arenaTab: String = ArenaSubTab.BATTLE.rawValue,
    val showInspector: Boolean = false,
    val imageCacheLimitMb: Int = 256,
    val themeMode: ThemeMode = ThemeMode.SYSTEM,
    val dynamicColor: Boolean = true,
    val rememberedSections: Map<String, String> = emptyMap(),
)

interface AppPreferencesStore {
    suspend fun load(): StoredPreferencesSnapshot
    /** Returns true when saved cleanly (or no token needed); false when secure token encryption failed. */
    suspend fun saveServerConfig(url: String, token: String, tokenOrigin: String?): Boolean
    suspend fun saveSelectedSection(section: AppSection)
    suspend fun saveRememberedSection(workspace: AppWorkspace, section: AppSection)
    suspend fun saveArenaTab(tab: ArenaSubTab)
    suspend fun saveShowInspector(show: Boolean)
    suspend fun saveImageCacheLimitMb(mb: Int)
    suspend fun saveThemeMode(mode: ThemeMode)
    suspend fun saveDynamicColor(enabled: Boolean)
    suspend fun getString(key: String): String?
    suspend fun putString(key: String, value: String?)
}

/**
 * Encrypts sensitive strings (API token) using an Android Keystore AES-256-GCM key.
 * Never falls back to plaintext storage when Keystore is unavailable or fails.
 */
internal object TokenCrypto {
    private const val KEYSTORE_PROVIDER = "AndroidKeyStore"
    private const val KEY_ALIAS = "monlearner_api_token_key_v1"
    private const val TRANSFORMATION = "AES/GCM/NoPadding"
    private const val IV_LEN = 12
    private const val PREFIX = "v1:"

    private fun getExistingKey(): SecretKey? = runCatching {
        val ks = KeyStore.getInstance(KEYSTORE_PROVIDER).apply { load(null) }
        ks.getKey(KEY_ALIAS, null) as? SecretKey
    }.getOrNull()

    private fun getOrCreateKey(): SecretKey? = getExistingKey() ?: runCatching {
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE_PROVIDER)
        val spec = KeyGenParameterSpec.Builder(
            KEY_ALIAS,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build()
        gen.init(spec)
        gen.generateKey()
    }.getOrNull()

    /** Returns encrypted ciphertext with `v1:` prefix, or null if Keystore encryption failed. */
    fun encrypt(plainText: String): String? {
        if (plainText.isEmpty()) return ""
        val key = getOrCreateKey() ?: return null
        return runCatching {
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, key)
            val iv = cipher.iv
            val encrypted = cipher.doFinal(plainText.toByteArray(StandardCharsets.UTF_8))
            val combined = ByteArray(iv.size + encrypted.size)
            System.arraycopy(iv, 0, combined, 0, iv.size)
            System.arraycopy(encrypted, 0, combined, iv.size, encrypted.size)
            PREFIX + Base64.encodeToString(combined, Base64.NO_WRAP)
        }.getOrNull()
    }

    /** Decrypts a `v1:` value; refuses unencrypted plaintext values and returns null on failure. */
    fun decrypt(stored: String): String? {
        if (stored.isEmpty()) return ""
        if (!stored.startsWith(PREFIX)) return null
        val key = getExistingKey() ?: return null
        return runCatching {
            val combined = Base64.decode(stored.removePrefix(PREFIX), Base64.NO_WRAP)
            if (combined.size <= IV_LEN) return@runCatching null
            val iv = combined.copyOfRange(0, IV_LEN)
            val ciphertext = combined.copyOfRange(IV_LEN, combined.size)
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, iv))
            String(cipher.doFinal(ciphertext), StandardCharsets.UTF_8)
        }.getOrNull()
    }
}

class DataStoreAppPreferences(context: Context) : AppPreferencesStore {
    private val dataStore = context.applicationContext.monLearnerDataStore

    private object Keys {
        val SERVER_URL = stringPreferencesKey("monlearner.serverURL")
        val API_TOKEN_ENC = stringPreferencesKey("monlearner.apiTokenEnc")
        val API_TOKEN_ORIGIN = stringPreferencesKey("monlearner.apiTokenOrigin")
        val SELECTED_SECTION = stringPreferencesKey("monlearner.selectedSection")
        val ARENA_TAB = stringPreferencesKey("monlearner.arenaTab")
        val SHOW_INSPECTOR = booleanPreferencesKey("monlearner.showInspector")
        val IMAGE_CACHE_LIMIT_MB = intPreferencesKey("monlearner.imageCacheLimitMB")
        val THEME_MODE = stringPreferencesKey("monlearner.themeMode")
        val DYNAMIC_COLOR = booleanPreferencesKey("monlearner.dynamicColor")
        fun remembered(workspace: AppWorkspace) =
            stringPreferencesKey("monlearner.workspace.${workspace.rawValue}.lastSection")
    }

    override suspend fun load(): StoredPreferencesSnapshot = runCatching {
        val prefs = dataStore.data.first()
        val remembered = buildMap {
            for (ws in AppWorkspace.entries) {
                prefs[Keys.remembered(ws)]?.let { put(ws.rawValue, it) }
            }
        }
        StoredPreferencesSnapshot(
            serverUrl = prefs[Keys.SERVER_URL] ?: "http://127.0.0.1:8766",
            apiToken = TokenCrypto.decrypt(prefs[Keys.API_TOKEN_ENC].orEmpty()).orEmpty(),
            apiTokenOrigin = prefs[Keys.API_TOKEN_ORIGIN],
            selectedSection = prefs[Keys.SELECTED_SECTION] ?: AppSection.ARENA.rawValue,
            arenaTab = prefs[Keys.ARENA_TAB] ?: ArenaSubTab.BATTLE.rawValue,
            showInspector = prefs[Keys.SHOW_INSPECTOR] ?: false,
            imageCacheLimitMb = (prefs[Keys.IMAGE_CACHE_LIMIT_MB] ?: 256).coerceIn(64, 1024),
            themeMode = ThemeMode.fromRaw(prefs[Keys.THEME_MODE]),
            dynamicColor = prefs[Keys.DYNAMIC_COLOR] ?: true,
            rememberedSections = remembered,
        )
    }.getOrElse { StoredPreferencesSnapshot() }

    private suspend fun safeEdit(block: (androidx.datastore.preferences.core.MutablePreferences) -> Unit): Boolean {
        return try {
            dataStore.edit(block)
            true
        } catch (e: CancellationException) {
            throw e
        } catch (_: Throwable) {
            false
        }
    }

    override suspend fun saveServerConfig(url: String, token: String, tokenOrigin: String?): Boolean {
        if (token.isEmpty() || tokenOrigin.isNullOrEmpty()) {
            return safeEdit { prefs ->
                prefs[Keys.SERVER_URL] = url
                prefs.remove(Keys.API_TOKEN_ENC)
                prefs.remove(Keys.API_TOKEN_ORIGIN)
            }
        }
        val encrypted = TokenCrypto.encrypt(token)
        if (encrypted == null) {
            // Persist URL only; never write plaintext credentials to disk.
            safeEdit { prefs -> prefs[Keys.SERVER_URL] = url }
            return false
        }
        return safeEdit { prefs ->
            prefs[Keys.SERVER_URL] = url
            prefs[Keys.API_TOKEN_ENC] = encrypted
            prefs[Keys.API_TOKEN_ORIGIN] = tokenOrigin
        }
    }

    override suspend fun saveSelectedSection(section: AppSection) {
        safeEdit { it[Keys.SELECTED_SECTION] = section.rawValue }
    }

    override suspend fun saveRememberedSection(workspace: AppWorkspace, section: AppSection) {
        safeEdit { it[Keys.remembered(workspace)] = section.rawValue }
    }

    override suspend fun saveArenaTab(tab: ArenaSubTab) {
        safeEdit { it[Keys.ARENA_TAB] = tab.rawValue }
    }

    override suspend fun saveShowInspector(show: Boolean) {
        safeEdit { it[Keys.SHOW_INSPECTOR] = show }
    }

    override suspend fun saveImageCacheLimitMb(mb: Int) {
        safeEdit { it[Keys.IMAGE_CACHE_LIMIT_MB] = mb.coerceIn(64, 1024) }
    }

    override suspend fun saveThemeMode(mode: ThemeMode) {
        safeEdit { it[Keys.THEME_MODE] = mode.rawValue }
    }

    override suspend fun saveDynamicColor(enabled: Boolean) {
        safeEdit { it[Keys.DYNAMIC_COLOR] = enabled }
    }

    override suspend fun getString(key: String): String? =
        runCatching { dataStore.data.first()[stringPreferencesKey(key)] }.getOrNull()

    override suspend fun putString(key: String, value: String?) {
        val prefKey = stringPreferencesKey(key)
        safeEdit { prefs ->
            if (value == null) prefs.remove(prefKey) else prefs[prefKey] = value
        }
    }
}

class InMemoryAppPreferences(
    private var snapshot: StoredPreferencesSnapshot = StoredPreferencesSnapshot(),
) : AppPreferencesStore {
    private val kv = mutableMapOf<String, String>()

    override suspend fun load(): StoredPreferencesSnapshot = snapshot

    override suspend fun saveServerConfig(url: String, token: String, tokenOrigin: String?): Boolean {
        snapshot = snapshot.copy(
            serverUrl = url,
            apiToken = if (tokenOrigin.isNullOrEmpty()) "" else token,
            apiTokenOrigin = if (token.isEmpty()) null else tokenOrigin,
        )
        return true
    }

    override suspend fun saveSelectedSection(section: AppSection) {
        snapshot = snapshot.copy(selectedSection = section.rawValue)
    }

    override suspend fun saveRememberedSection(workspace: AppWorkspace, section: AppSection) {
        snapshot = snapshot.copy(
            rememberedSections = snapshot.rememberedSections + (workspace.rawValue to section.rawValue),
        )
    }

    override suspend fun saveArenaTab(tab: ArenaSubTab) {
        snapshot = snapshot.copy(arenaTab = tab.rawValue)
    }

    override suspend fun saveShowInspector(show: Boolean) {
        snapshot = snapshot.copy(showInspector = show)
    }

    override suspend fun saveImageCacheLimitMb(mb: Int) {
        snapshot = snapshot.copy(imageCacheLimitMb = mb.coerceIn(64, 1024))
    }

    override suspend fun saveThemeMode(mode: ThemeMode) {
        snapshot = snapshot.copy(themeMode = mode)
    }

    override suspend fun saveDynamicColor(enabled: Boolean) {
        snapshot = snapshot.copy(dynamicColor = enabled)
    }

    override suspend fun getString(key: String): String? = kv[key]

    override suspend fun putString(key: String, value: String?) {
        if (value == null) kv.remove(key) else kv[key] = value
    }
}
