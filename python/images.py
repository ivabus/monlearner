import errno
import hashlib
import io
import json
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import pillow_jxl  # noqa: F401  # Registers JPEG XL with Pillow.
from PIL import Image, ImageOps

MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_AXIS = 32_768
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".webp", ".avif", ".jxl", ".gif", ".bmp", ".tiff", ".tif"}
IMAGE_QUERY = "mime:jpeg,png,webp,avif,jxl,gif"
LOCAL_MONBOORU = "http://effundam-x.local:8455"
DEFAULT_GALLERIES = ("default", "streaming")


class ImageError(ValueError):
    pass


class MonbooruError(RuntimeError):
    def __init__(self, message, status=None, code=None):
        super().__init__(message)
        self.status = status
        self.code = code


def read_bytes(stream):
    data = stream.read(MAX_BYTES + 1)
    if not data:
        raise ImageError("Пустой файл изображения.")
    if len(data) > MAX_BYTES:
        raise ImageError("Файл изображения больше 64 МиБ.")
    return data


def decode_image(data):
    try:
        with Image.open(io.BytesIO(data)) as original:
            if max(original.size) > MAX_AXIS:
                raise ImageError(f"Ширина или высота изображения больше {MAX_AXIS} пикселей.")
            if original.width * original.height > MAX_PIXELS:
                raise ImageError("Изображение больше 50 мегапикселей.")
            image = ImageOps.exif_transpose(original)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.getchannel("A"))
                return background
            return image.convert("RGB")
    except ImageError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise ImageError("Не удалось декодировать изображение.") from error


def md5_bytes(data):
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def image_files(root):
    return (path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


UPSTREAM = build_opener(ProxyHandler({}), NoRedirect())


def _direct_get(request):
    # Keep credentials off the command line and never follow redirects.
    header = request.get_header("Authorization")
    if "\r" in header or "\n" in header:
        raise ValueError("Некорректный токен monbooru.")
    result = subprocess.run(
        ["/usr/bin/curl", "-q", "--silent", "--globoff", "--noproxy", "*",
         "--proto", "=http,https", "--max-time", "20", "--max-filesize", str(MAX_BYTES),
         "--header", "@-", "--write-out", "%{http_code}", "--url", request.full_url],
        input=f"Authorization: {header}\n".encode(), stdout=subprocess.PIPE,
    )
    if result.returncode:
        raise URLError(f"curl: {result.returncode}")
    status = int(result.stdout[-3:])
    response = io.BytesIO(result.stdout[:-3])
    response.length = len(result.stdout) - 3
    if not 200 <= status < 300:
        raise HTTPError(request.full_url, status, "HTTP error", {}, response)
    return response


@dataclass(frozen=True)
class Monbooru:
    url: str
    token: str
    gallery: str = ""
    galleries: tuple[str, ...] = ()
    training_fallback: bool = False

    def __post_init__(self):
        url = urlsplit(self.url)
        if (
            url.scheme not in ("http", "https") or not url.hostname
            or url.username is not None or url.query or url.fragment
        ):
            raise ValueError("Укажите корректный HTTP(S)-адрес monbooru.")
        if not self.token:
            raise ValueError("Укажите токен monbooru с правом read.")

    def open(self, endpoint, *, gallery=None, method=None, data=None, headers=None, **params):
        gallery = self.gallery if gallery is None else gallery
        if gallery:
            params["gallery"] = gallery
        url = f"{self.url.rstrip('/')}/api/v1/{endpoint}"
        if params:
            url += "?" + urlencode(params)
        request = Request(
            url, data=data, method=method,
            headers={**(headers or {}), "Authorization": f"Bearer {self.token}"},
        )
        try:
            try:
                return UPSTREAM.open(request, timeout=120 if data is not None else 20)
            except URLError as error:
                if (self.training_fallback and sys.platform == "darwin" and request.get_method() == "GET"
                        and not headers and getattr(error.reason, "errno", None) == errno.EHOSTUNREACH):
                    return _direct_get(request)
                raise
        except HTTPError as error:
            status = error.code
            code = None
            with error:
                if status == 400:
                    try:
                        code = json.loads(error.read(4096)).get("code")
                    except (ValueError, AttributeError, OSError, HTTPException):
                        pass
            messages = {
                400: "monbooru отклонил запрос. Проверьте фильтр и имя галереи.",
                401: "monbooru отклонил токен. Проверьте право read.",
                403: "monbooru отклонил запрос. Проверьте права токена для галереи.",
                404: "Файл не найден в галерее monbooru.",
            }
            raise MonbooruError(messages.get(status, f"monbooru вернул HTTP {status}."), status, code) from error
        except (URLError, OSError, HTTPException) as error:
            raise MonbooruError("Не удалось связаться с monbooru.") from error

    def original(self, image_id, gallery=None):
        with self.open(f"images/{image_id}/file", gallery=gallery) as response:
            try:
                expected = response.length
                if expected is not None and expected > MAX_BYTES:
                    raise ImageError("Файл изображения больше 64 МиБ.")
                data = read_bytes(response)
                if expected is not None and len(data) != expected:
                    raise MonbooruError("monbooru передал файл не полностью.")
                return data
            except (OSError, HTTPException) as error:
                raise MonbooruError("monbooru передал файл не полностью.") from error

    def original_by_md5(self, md5):
        mismatched = False
        for _, item in self.search_md5s({md5}):
            try:
                data = self.original(item["id"], self.gallery_for(item))
            except MonbooruError as error:
                if error.status != 404:
                    raise
                continue
            if md5_bytes(data) == md5:
                return data
            mismatched = True
        if mismatched:
            raise MonbooruError("MD5 оригинала отличается от сохранённой оценки.", 409)
        raise MonbooruError("Изображение отсутствует в подключённых галереях.", 404)

    def search_md5s(self, md5s, *, query=""):
        md5_query = " OR ".join(f"md5:{md5}" for md5 in sorted(md5s))
        combined = f"( {query} ) AND ( {md5_query} )" if query else md5_query
        for item in self.search(combined, sort="id", limit=len(md5s)):
            if item.get("is_missing"):
                continue
            reported_md5 = item.get("md5")
            if isinstance(reported_md5, str) and (md5 := reported_md5.lower()) in md5s:
                yield md5, item

    def random_image(self, query):
        if query:
            query = f"{IMAGE_QUERY} AND ( {query} )"
        else:
            query = IMAGE_QUERY
        results = self.search(query, sort="random", limit=1)
        return random.choice(results) if results else None

    def search(self, query, *, sort, limit, order=None):
        combined = []
        params = {"q": query, "sort": sort, "limit": limit, "include_total": "false"}
        if order is not None:
            params["order"] = order
        for gallery in self.galleries or (self.gallery,):
            try:
                with self.open("images/search", gallery=gallery, **params) as response:
                    results = json.load(response)["results"]
                    if not isinstance(results, list) or any(
                        not isinstance(item, dict) or type(item.get("id")) is not int or item["id"] < 1
                        for item in results
                    ):
                        raise ValueError
                    combined.extend(dict(item, gallery=gallery or self.gallery_for(item)) for item in results)
            except MonbooruError as error:
                if len(self.galleries) < 2 or error.code != "invalid_gallery":
                    raise
            except (TypeError, ValueError, KeyError, OSError, HTTPException) as error:
                raise MonbooruError("Не удалось прочитать результаты поиска monbooru.") from error
        return combined

    def gallery_for(self, image):
        if image.get("gallery"):
            return image["gallery"]
        path = image.get("thumbnail_url") or ""
        if not isinstance(path, str):
            return self.gallery
        match = re.fullmatch(r"/thumbnails/([^/]+)/\d+\.jpg", path)
        return unquote(match[1]) if match else self.gallery
