package dev.ivabus.monlearner.core.network

import dev.ivabus.monlearner.core.model.ServerStatus
import dev.ivabus.monlearner.core.model.SfwConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.serialization.DeserializationStrategy
import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.serializer
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.net.URLEncoder
import java.nio.charset.StandardCharsets
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class ApiException(
    val status: Int,
    override val message: String,
    val code: String? = null,
) : Exception(message.ifBlank { "Ошибка сервера (HTTP $status)" })

@Serializable
private data class ErrorBody(
    val error: String? = null,
    val message: String? = null,
    val code: String? = null,
)

data class HttpResponseMeta(
    val status: Int,
    val headers: Map<String, String>,
) {
    fun header(name: String): String? =
        headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
}

val MonLearnerJson: Json = Json {
    ignoreUnknownKeys = true
    isLenient = true
    coerceInputValues = true
    explicitNulls = false
}

/**
 * Origin-aware Bearer auth network interceptor: attaches `Authorization: Bearer <token>` ONLY
 * when the hop URL shares the exact scheme/host/port origin with [baseOrigin], and strips it on
 * cross-origin redirects so credentials never leak to external hosts.
 */
class OriginAuthNetworkInterceptor(
    private val baseOrigin: String?,
    private val apiToken: String,
) : Interceptor {
    override fun intercept(chain: Interceptor.Chain): okhttp3.Response {
        val original = chain.request()
        val targetOrigin = MonLearnerApiClient.origin(original.url)
        val sameOrigin = baseOrigin != null && targetOrigin == baseOrigin
        val builder = original.newBuilder()
        if (sameOrigin && apiToken.isNotEmpty() && MonLearnerApiClient.isValidHeaderToken(apiToken)) {
            builder.header("Authorization", "Bearer $apiToken")
        } else {
            builder.removeHeader("Authorization")
        }
        return chain.proceed(builder.build())
    }
}

class MonLearnerApiClient(
    val baseUrl: HttpUrl,
    val apiToken: String = "",
    timeoutSeconds: Long = 60L,
    val json: Json = MonLearnerJson,
) {
    val baseOrigin: String? = origin(baseUrl)

    val httpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(timeoutSeconds.coerceAtMost(30L), TimeUnit.SECONDS)
        .readTimeout(timeoutSeconds, TimeUnit.SECONDS)
        .writeTimeout(timeoutSeconds, TimeUnit.SECONDS)
        .callTimeout(maxOf(600L, timeoutSeconds + 60L), TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .addNetworkInterceptor(OriginAuthNetworkInterceptor(baseOrigin, apiToken))
        .build()

    private val probeClient: OkHttpClient = httpClient.newBuilder()
        .connectTimeout(4L, TimeUnit.SECONDS)
        .readTimeout(4L, TimeUnit.SECONDS)
        .callTimeout(5L, TimeUnit.SECONDS)
        .build()

    private val sseClient: OkHttpClient = httpClient.newBuilder()
        .readTimeout(0L, TimeUnit.SECONDS)
        .callTimeout(0L, TimeUnit.SECONDS)
        .build()

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        fun origin(url: HttpUrl): String? {
            val scheme = url.scheme.lowercase()
            if (scheme != "http" && scheme != "https") return null
            val host = url.host.lowercase()
            if (host.isEmpty()) return null
            return "$scheme://$host:${url.port}"
        }

        fun validatedServerUrl(rawUrl: String): HttpUrl? {
            val trimmed = rawUrl.trim()
            if (trimmed.isEmpty()) return null
            val parsed = trimmed.toHttpUrlOrNull() ?: return null
            val scheme = parsed.scheme.lowercase()
            if (scheme != "http" && scheme != "https") return null
            if (parsed.username.isNotEmpty() || parsed.password.isNotEmpty()) return null
            if (parsed.host.isEmpty()) return null
            if (parsed.port !in 1..65535) return null
            return parsed
        }

        fun isValidHeaderToken(token: String): Boolean =
            token.isNotEmpty() && token.all { it.code in 0x21..0x7E }

        fun encodeQueryComponent(value: String): String {
            // URLSearchParams treats '+' as space, so encode spaces as %20 and '+' as %2B.
            return URLEncoder.encode(value, StandardCharsets.UTF_8.name())
                .replace("+", "%20")
                .replace("%2B", "%2B")
        }
    }

    fun resolveUrl(path: String, query: List<Pair<String, String>> = emptyList()): HttpUrl {
        val rawBase: HttpUrl = if (
            !path.startsWith("/") &&
            (path.startsWith("http://", ignoreCase = true) || path.startsWith("https://", ignoreCase = true))
        ) {
            path.toHttpUrlOrNull() ?: baseUrl
        } else {
            val cleanPath = if (path.startsWith("/")) path else "/$path"
            baseUrl.resolve(cleanPath) ?: baseUrl
        }
        if (query.isEmpty()) return rawBase

        val existingQuery = rawBase.encodedQuery
        val extraPairs = query.map { (k, v) ->
            "${encodeQueryComponent(k)}=${encodeQueryComponent(v)}"
        }
        val mergedQuery = buildString {
            if (!existingQuery.isNullOrEmpty()) {
                append(existingQuery.replace("+", "%2B"))
                append('&')
            }
            append(extraPairs.joinToString("&"))
        }
        return rawBase.newBuilder()
            .encodedQuery(mergedQuery)
            .build()
    }

    fun resolveUrlString(path: String, query: List<Pair<String, String>> = emptyList()): String =
        resolveUrl(path, query).toString()

    suspend fun probeServer(): ServerStatus = probeServerWithSfw().first

    suspend fun probeServerWithSfw(): Pair<ServerStatus, SfwConfig?> = withContext(Dispatchers.IO) {
        try {
            val request = Request.Builder()
                .url(resolveUrl("/api/sfw"))
                .get()
                .build()
            val call = probeClient.newCall(request)
            call.awaitResponse().use { response ->
                if (response.code == 401 || response.code == 403) {
                    return@withContext ServerStatus.AuthorizationFailed(response.code) to null
                }
                if (response.code !in 200..299) {
                    return@withContext ServerStatus.Disconnected to null
                }
                val body = readWithCallCancellation(call) { response.body?.string().orEmpty() }
                val cfg = json.decodeFromString(SfwConfig.serializer(), body)
                ServerStatus.Connected to cfg
            }
        } catch (e: CancellationException) {
            throw e
        } catch (_: Throwable) {
            ServerStatus.Disconnected to null
        }
    }

    suspend inline fun <reified T> get(
        path: String,
        query: List<Pair<String, String>> = emptyList(),
    ): T = get(path, serializer(), query)

    suspend fun <T> get(
        path: String,
        deserializer: DeserializationStrategy<T>,
        query: List<Pair<String, String>> = emptyList(),
    ): T {
        val (bytes, meta) = executeBytes(method = "GET", path = path, query = query)
        return decode(deserializer, bytes, meta.status)
    }

    suspend inline fun <reified T> getWithMeta(
        path: String,
        query: List<Pair<String, String>> = emptyList(),
    ): Pair<T, HttpResponseMeta> = getWithMeta(path, serializer(), query)

    suspend fun <T> getWithMeta(
        path: String,
        deserializer: DeserializationStrategy<T>,
        query: List<Pair<String, String>> = emptyList(),
    ): Pair<T, HttpResponseMeta> {
        val (bytes, meta) = executeBytes(method = "GET", path = path, query = query)
        return decode(deserializer, bytes, meta.status) to meta
    }

    suspend inline fun <reified Res, reified Req> post(
        path: String,
        body: Req,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ): Res = post(path, body, serializer(), serializer(), query, timeoutSeconds)

    suspend fun <Res, Req> post(
        path: String,
        body: Req,
        requestSerializer: KSerializer<Req>,
        responseDeserializer: DeserializationStrategy<Res>,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ): Res {
        val encoded = json.encodeToString(requestSerializer, body).toByteArray(StandardCharsets.UTF_8)
        val (bytes, meta) = executeBytes(
            method = "POST",
            path = path,
            query = query,
            bodyBytes = encoded,
            contentType = "application/json; charset=utf-8",
            timeoutSeconds = timeoutSeconds,
        )
        return decode(responseDeserializer, bytes, meta.status)
    }

    suspend inline fun <reified Req> postUnit(
        path: String,
        body: Req,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ) = postUnit(path, body, serializer(), query, timeoutSeconds)

    suspend fun <Req> postUnit(
        path: String,
        body: Req,
        requestSerializer: KSerializer<Req>,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ) {
        val encoded = json.encodeToString(requestSerializer, body).toByteArray(StandardCharsets.UTF_8)
        executeBytes(
            method = "POST",
            path = path,
            query = query,
            bodyBytes = encoded,
            contentType = "application/json; charset=utf-8",
            timeoutSeconds = timeoutSeconds,
        )
    }

    suspend inline fun <reified Res> postEmpty(
        path: String,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ): Res = postEmpty(path, serializer(), query, timeoutSeconds)

    suspend fun <Res> postEmpty(
        path: String,
        responseDeserializer: DeserializationStrategy<Res>,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ): Res {
        val (bytes, meta) = executeBytes(
            method = "POST",
            path = path,
            query = query,
            bodyBytes = "{}".toByteArray(StandardCharsets.UTF_8),
            contentType = "application/json; charset=utf-8",
            timeoutSeconds = timeoutSeconds,
        )
        return decode(responseDeserializer, bytes, meta.status)
    }

    suspend inline fun <reified Res> postRawData(
        path: String,
        data: ByteArray,
        contentType: String,
        query: List<Pair<String, String>> = emptyList(),
        extraHeaders: Map<String, String> = emptyMap(),
        timeoutSeconds: Long? = null,
    ): Res = postRawData(path, data, contentType, serializer(), query, extraHeaders, timeoutSeconds)

    suspend fun <Res> postRawData(
        path: String,
        data: ByteArray,
        contentType: String,
        responseDeserializer: DeserializationStrategy<Res>,
        query: List<Pair<String, String>> = emptyList(),
        extraHeaders: Map<String, String> = emptyMap(),
        timeoutSeconds: Long? = null,
    ): Res {
        val (bytes, meta) = executeBytes(
            method = "POST",
            path = path,
            query = query,
            bodyBytes = data,
            contentType = contentType,
            extraHeaders = extraHeaders,
            timeoutSeconds = timeoutSeconds,
        )
        return decode(responseDeserializer, bytes, meta.status)
    }

    suspend fun postJsonRaw(
        path: String,
        rawJson: String,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ): JsonElement {
        val (bytes, meta) = executeBytes(
            method = "POST",
            path = path,
            query = query,
            bodyBytes = rawJson.toByteArray(StandardCharsets.UTF_8),
            contentType = "application/json; charset=utf-8",
            timeoutSeconds = timeoutSeconds,
        )
        return decode(JsonElement.serializer(), bytes, meta.status)
    }

    suspend fun getData(
        path: String,
        query: List<Pair<String, String>> = emptyList(),
        timeoutSeconds: Long? = null,
    ): Pair<ByteArray, HttpResponseMeta> =
        executeBytes(method = "GET", path = path, query = query, timeoutSeconds = timeoutSeconds)

    fun streamLines(
        path: String,
        query: List<Pair<String, String>> = emptyList(),
    ): Flow<String> = callbackFlow {
        val request = Request.Builder()
            .url(resolveUrl(path, query))
            .header("Accept", "text/event-stream")
            .get()
            .build()
        val call = sseClient.newCall(request)
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                if (call.isCanceled()) close()
                else close(ApiException(status = 0, message = e.message ?: "Ошибка сети"))
            }

            override fun onResponse(call: Call, response: Response) {
                try {
                    response.use { res ->
                        if (res.code !in 200..299) {
                            close(ApiException(res.code, "HTTP ${res.code}"))
                            return
                        }
                        val source = res.body?.source()
                        if (source == null) {
                            close(ApiException(res.code, "Пустой поток SSE."))
                            return
                        }
                        while (!call.isCanceled() && !source.exhausted()) {
                            val line = source.readUtf8Line() ?: break
                            val sent = trySend(line)
                            if (sent.isClosed) {
                                call.cancel()
                                break
                            }
                        }
                    }
                    close()
                } catch (e: IOException) {
                    if (call.isCanceled()) close()
                    else close(ApiException(status = 0, message = e.message ?: "Ошибка сети"))
                } catch (e: Throwable) {
                    close(e)
                }
            }
        })
        awaitClose { call.cancel() }
    }.flowOn(Dispatchers.IO)

    private suspend fun Call.awaitResponse(): Response = suspendCancellableCoroutine { cont ->
        cont.invokeOnCancellation { cancel() }
        enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                if (cont.isActive) cont.resumeWithException(e)
            }

            override fun onResponse(call: Call, response: Response) {
                if (cont.isActive) {
                    cont.resume(response) { _, _, _ ->
                        response.close()
                    }
                } else {
                    response.close()
                }
            }
        })
    }

    private suspend fun <T> readWithCallCancellation(call: Call, block: () -> T): T = coroutineScope {
        val completed = java.util.concurrent.atomic.AtomicBoolean(false)
        val watcher = launch(Dispatchers.Unconfined) {
            try {
                awaitCancellation()
            } finally {
                if (!completed.get()) call.cancel()
            }
        }
        try {
            withContext(Dispatchers.IO) { block() }.also { completed.set(true) }
        } finally {
            completed.set(true)
            watcher.cancel()
        }
    }

    private suspend fun executeBytes(
        method: String,
        path: String,
        query: List<Pair<String, String>> = emptyList(),
        bodyBytes: ByteArray? = null,
        contentType: String? = null,
        extraHeaders: Map<String, String> = emptyMap(),
        timeoutSeconds: Long? = null,
    ): Pair<ByteArray, HttpResponseMeta> = withContext(Dispatchers.IO) {
        val client = if (timeoutSeconds != null) {
            httpClient.newBuilder()
                .readTimeout(timeoutSeconds, TimeUnit.SECONDS)
                .writeTimeout(timeoutSeconds, TimeUnit.SECONDS)
                .callTimeout(maxOf(600L, timeoutSeconds + 60L), TimeUnit.SECONDS)
                .build()
        } else {
            httpClient
        }
        val reqBuilder = Request.Builder().url(resolveUrl(path, query))
        extraHeaders.forEach { (k, v) ->
            if (!k.equals("Authorization", ignoreCase = true)) {
                reqBuilder.header(k, v)
            }
        }
        val mediaType = (contentType?.toMediaType() ?: JSON_MEDIA_TYPE)
        when (method) {
            "GET" -> reqBuilder.get()
            "POST" -> reqBuilder.post((bodyBytes ?: ByteArray(0)).toRequestBody(mediaType))
            else -> reqBuilder.method(method, bodyBytes?.toRequestBody(mediaType))
        }
        val call = client.newCall(reqBuilder.build())
        try {
            call.awaitResponse().use { response ->
                ensureActive()
                val data = readWithCallCancellation(call) { response.body?.bytes() ?: ByteArray(0) }
                ensureActive()
                val headersMap = buildMap {
                    for (name in response.headers.names()) {
                        put(name, response.headers[name].orEmpty())
                    }
                }
                val meta = HttpResponseMeta(status = response.code, headers = headersMap)
                if (response.code !in 200..299) {
                    val text = data.toString(StandardCharsets.UTF_8).trim()
                    val parsed = runCatching {
                        json.decodeFromString(ErrorBody.serializer(), text)
                    }.getOrNull()
                    val msg = parsed?.error
                        ?: parsed?.message
                        ?: text.ifEmpty { "HTTP ${response.code}" }
                    throw ApiException(status = response.code, message = msg, code = parsed?.code)
                }
                data to meta
            }
        } catch (e: CancellationException) {
            call.cancel()
            throw e
        } catch (e: ApiException) {
            throw e
        } catch (e: IOException) {
            ensureActive()
            throw ApiException(status = 0, message = e.message ?: "Ошибка сети")
        }
    }

    private suspend fun <T> decode(
        deserializer: DeserializationStrategy<T>,
        bytes: ByteArray,
        status: Int,
    ): T = withContext(Dispatchers.Default) {
        val text = bytes.toString(StandardCharsets.UTF_8)
        try {
            json.decodeFromString(deserializer, text)
        } catch (e: Exception) {
            val preview = text.take(240)
            throw ApiException(
                status = status,
                message = "Ошибка разбора JSON: ${e.message ?: e::class.simpleName} · $preview",
            )
        }
    }

    fun shutdown() {
        httpClient.dispatcher.cancelAll()
        probeClient.dispatcher.cancelAll()
        sseClient.dispatcher.cancelAll()
    }
}
