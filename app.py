"""IMC Trainer — локальный тренажёр для подготовки к International Mathematics Competition.

Запуск:
    streamlit run app.py

Настройки подключения и пароль для входа сохраняются в config.json,
прогресс и история — в progress.json. Оба файла лежат рядом с приложением
и добавлены в .gitignore.

Если config.json отсутствует (например, на Streamlit Community Cloud),
ключ, Base URL и пароль читаются из st.secrets: GEMINI_API_KEY, BASE_URL,
APP_PASSWORD. Локальный config.json имеет приоритет.
"""

from __future__ import annotations

import hmac
import io
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st
from google import genai
from google.genai import types
from PIL import Image, ImageOps
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
BOOKS_DIR = APP_DIR / "books"
# На Linux (Streamlit Cloud) регистр важен: локально папка может называться Books.
if not BOOKS_DIR.exists() and (APP_DIR / "Books").is_dir():
    BOOKS_DIR = APP_DIR / "Books"
CONFIG_PATH = APP_DIR / "config.json"
PROGRESS_PATH = APP_DIR / "progress.json"
MAX_CONTEXT_CHARS = 100_000
MAX_IMAGE_SIDE = 2200
BOOK_SUFFIXES = {".pdf", ".txt", ".md"}
HISTORY_PAGE_SIZE = 20
DEFAULT_PASSWORD = "imc2026"

KIND_META = {
    "theory": ("📘", "Конспект"),
    "problem": ("🧩", "Задача"),
    "review": ("🧑‍⚖️", "Проверка"),
}

_PROGRESS_LOCK = threading.RLock()

MODELS = ["gemini-3.8-flash", "gemini-3.1-pro-preview", "gemini-4-hydrogen"]

SECTIONS = [
    "Математический анализ",
    "Линейная алгебра и аналитическая геометрия",
    "Комбинаторика",
    "Алгебра и теория чисел",
    "ТФКП",
    "Дифференциальные уравнения",
    "Теория вероятностей",
    "Смешанный (IMC)",
]

LEVELS = [
    "Разминка (база 1 курса)",
    "Уровень IMC: задачи №1–2",
    "Уровень IMC: сложные задачи №3–5",
]

LEVEL_GUIDANCE = {
    "Разминка (база 1 курса)": (
        "Уверенная база первого курса. Задача должна решаться за 10–20 минут, "
        "но не быть шаблонным упражнением: нужна одна аккуратная идея."
    ),
    "Уровень IMC: задачи №1–2": (
        "Первые задачи IMC: доступная формулировка, 1–2 ключевые идеи, "
        "аккуратная техника и ясное доказательство."
    ),
    "Уровень IMC: сложные задачи №3–5": (
        "Сложные задачи IMC: нетривиальная идея, возможна многошаговая конструкция. "
        "Решение рассчитано на 30–60 минут размышлений."
    ),
}

# ---------------------------------------------------------------------------
# Страница и оформление
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IMC Trainer",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px;}
      [data-testid="stSidebar"] {background: linear-gradient(180deg, rgba(99,102,241,0.07), transparent 45%);}
      [data-testid="stSidebar"] .block-container {padding-top: 1.4rem;}
      h1, h2, h3 {letter-spacing: -0.015em;}
      .stButton > button {border-radius: 0.65rem; font-weight: 600;}
      div[data-testid="stTabs"] button {font-size: 0.98rem;}
      div[data-testid="stExpander"] details {border-radius: 0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Локальное хранилище: config.json и progress.json
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def format_datetime(value: str) -> str:
    try:
        return datetime.fromisoformat(value).strftime("%d.%m.%Y %H:%M")
    except (TypeError, ValueError):
        return value or "—"


def write_json_atomic(path: Path, data: dict) -> None:
    """Пишет JSON через временный файл, чтобы не оставить полузаписанный файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_path.replace(path)


def load_config() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_config(config: dict) -> None:
    try:
        write_json_atomic(CONFIG_PATH, config)
    except OSError as exc:
        st.warning(f"Не удалось сохранить config.json: {exc}")


def read_secret(name: str, default: str = "") -> str:
    """Безопасно читает строку из st.secrets.

    На локальной машине файла секретов может не быть, а на Streamlit Cloud
    может отсутствовать конкретный ключ — в обоих случаях возвращаем default.
    """
    try:
        value = st.secrets[name]
    except Exception:  # noqa: BLE001 — st.secrets может отсутствовать целиком
        return default
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def load_progress() -> dict:
    with _PROGRESS_LOCK:
        try:
            data = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return {"version": 1, "items": []}
    data.setdefault("version", 1)
    return data


def save_progress(data: dict) -> None:
    try:
        with _PROGRESS_LOCK:
            write_json_atomic(PROGRESS_PATH, data)
    except OSError as exc:
        st.warning(f"Не удалось сохранить progress.json: {exc}")


def add_history_item(item: dict) -> str:
    with _PROGRESS_LOCK:
        data = load_progress()
        entry = {
            **item,
            "id": uuid4().hex,
            "created_at": item.get("created_at") or now_iso(),
        }
        data["items"].append(entry)
        save_progress(data)
    return entry["id"]


def update_history_item(item_id: str | None, **fields) -> bool:
    if not item_id:
        return False
    with _PROGRESS_LOCK:
        data = load_progress()
        for entry in data["items"]:
            if entry.get("id") == item_id:
                entry.update(fields)
                save_progress(data)
                return True
    return False


def find_history_item(item_id: str | None) -> dict | None:
    if not item_id:
        return None
    for entry in load_progress()["items"]:
        if entry.get("id") == item_id:
            return entry
    return None


def clear_history() -> None:
    save_progress({"version": 1, "items": []})


def progress_stats(items: list[dict]) -> dict[str, dict[str, int]]:
    stats = {section: {"total": 0, "solved": 0} for section in SECTIONS}
    for entry in items:
        if entry.get("kind") != "problem":
            continue
        section = entry.get("section") or "Без раздела"
        stats.setdefault(section, {"total": 0, "solved": 0})
        stats[section]["total"] += 1
        if entry.get("solved"):
            stats[section]["solved"] += 1
    return stats


def history_entry_title(entry: dict) -> str:
    kind = entry.get("kind")
    if kind == "theory":
        return f"Конспект: {entry.get('topic') or 'общий обзор'}"
    if kind == "problem":
        for line in str(entry.get("text", "")).splitlines():
            cleaned = line.strip().lstrip("#").strip()
            if cleaned and cleaned.casefold() not in {"условие", "условие задачи"}:
                return cleaned[:90] + ("…" if len(cleaned) > 90 else "")
        return "Задача"
    if kind == "review":
        return "Проверка рукописного решения"
    return "Запись"


# ---------------------------------------------------------------------------
# Состояние сессии
# ---------------------------------------------------------------------------
# Локально настройки берутся из config.json. Если файла нет (Streamlit Cloud),
# читаем секреты из st.secrets. config.json при этом не создаётся, чтобы
# не перекрыть секреты на следующем запуске.
CONFIG_EXISTS = CONFIG_PATH.exists()

if CONFIG_EXISTS:
    USING_SECRETS = False
    _config = load_config()
    if not str(_config.get("password") or "").strip():
        # config.json от старой версии: добавляем пароль по умолчанию, не трогая ключ.
        _config["password"] = DEFAULT_PASSWORD
        save_config(_config)
else:
    _secret_api_key = read_secret("GEMINI_API_KEY")
    _secret_base_url = read_secret("BASE_URL").rstrip("/")
    _secret_password = read_secret("APP_PASSWORD")
    SECRETS_AVAILABLE = bool(
        _secret_api_key or _secret_base_url or _secret_password
    )
    USING_SECRETS = SECRETS_AVAILABLE

    if SECRETS_AVAILABLE:
        _config = {
            "api_key": _secret_api_key,
            "base_url": _secret_base_url,
            "model": MODELS[0],
            "password": _secret_password or DEFAULT_PASSWORD,
        }
    else:
        # Локальный первый запуск без config.json и без секретов:
        # создаём файл, чтобы настройки сохранялись между запусками.
        _config = {
            "api_key": "",
            "base_url": "",
            "model": MODELS[0],
            "password": DEFAULT_PASSWORD,
        }
        save_config(_config)

APP_PASSWORD = str(_config["password"])

_config_api_key = str(_config.get("api_key") or "").strip()
_config_base_url = str(_config.get("base_url") or "").strip().rstrip("/")
_config_model = _config.get("model") if _config.get("model") in MODELS else MODELS[0]

DEFAULTS = {
    "api_key": _config_api_key,
    "base_url": _config_base_url,
    "model": _config_model,
    "section": SECTIONS[0],
    "topic": "",
    "level": LEVELS[0],
    "selected_books": [],
    "theory": None,
    "problem": None,
    "hints": [],
    "solution": None,
    "check_problem_text": "",
    "review": None,
    "history_limit": HISTORY_PAGE_SIZE,
    "confirm_clear_history": False,
    "authenticated": False,
    "login_attempts": 0,
}
for state_key, state_value in DEFAULTS.items():
    st.session_state.setdefault(state_key, state_value)

st.session_state.setdefault("_auth_password_snapshot", None)
st.session_state.setdefault(
    "_config_snapshot",
    {
        "api_key": _config_api_key,
        "base_url": _config_base_url,
        "model": _config_model,
    },
)

# Если пароль поменяли в config.json, старые авторизованные сессии сбрасываются.
if (
    st.session_state.authenticated
    and st.session_state.get("_auth_password_snapshot") != APP_PASSWORD
):
    st.session_state.authenticated = False
    st.session_state["_auth_password_snapshot"] = None

# Папка books/ создаётся при запуске (на Windows уже существующая Books тоже подойдёт).
BOOKS_DIR.mkdir(parents=True, exist_ok=True)

# Создаём progress.json при первом запуске, чтобы файл можно было найти и отредактировать.
if not PROGRESS_PATH.exists():
    save_progress({"version": 1, "items": []})


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def list_books() -> list[Path]:
    """Все поддерживаемые файлы из books/, отсортированные по имени."""
    try:
        files = [
            path
            for path in BOOKS_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in BOOK_SUFFIXES
        ]
    except OSError:
        return []
    return sorted(files, key=lambda path: path.name.casefold())


@st.cache_data(show_spinner=False, max_entries=64)
def extract_book_text(path_str: str, mtime: float, size: int, limit: int) -> str:
    """Извлекает текст из PDF/TXT/MD. mtime и size — часть ключа кэша."""
    del mtime, size  # используются только для инвалидации кэша
    path = Path(path_str)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        parts: list[str] = []
        total = 0
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if not page_text:
                continue
            parts.append(page_text)
            total += len(page_text)
            if total >= limit:
                break
        text = "\n".join(parts)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return text[:limit]


def build_context(
    paths: list[Path], budget: int = MAX_CONTEXT_CHARS
) -> tuple[str, dict[str, str]]:
    """Склеивает тексты выбранных файлов, не превышая budget символов."""
    if not paths or budget <= 0:
        return "", {}

    chunks: list[str] = []
    stats: dict[str, str] = {}
    remaining = budget

    for path in paths:
        if remaining <= 0:
            stats[path.name] = "пропущен: лимит контекста исчерпан"
            continue
        try:
            file_stat = path.stat()
            text = extract_book_text(
                str(path), file_stat.st_mtime, file_stat.st_size, remaining
            )
        except Exception as exc:  # noqa: BLE001 — показываем проблему пользователю
            stats[path.name] = f"не удалось прочитать: {exc}"
            continue

        text = (text or "").strip()
        if not text:
            stats[path.name] = "текст не извлечён (возможно, скан без OCR)"
            continue

        chunks.append(f"### Источник: {path.name}\n{text}")
        stats[path.name] = f"{fmt_int(len(text))} символов"
        remaining -= len(text)

    return "\n\n".join(chunks), stats


def selected_book_paths() -> list[Path]:
    chosen = set(st.session_state.get("selected_books", []))
    return [path for path in list_books() if path.name in chosen]


def context_suffix(context: str) -> str:
    if not context:
        return ""
    return (
        "\n\n---\n**Материалы из базы знаний (используй как опору; "
        "при противоречиях приоритет у математической корректности):**\n\n"
        + context
    )


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, base_url: str) -> genai.Client:
    client = genai.Client(
        api_key=api_key,
        http_options={"base_url": base_url} if base_url else None,
    )
    return client


def friendly_error(exc: Exception) -> str:
    message = str(exc)
    low = message.lower()
    if any(token in low for token in ("api key", "unauthenticated", "401", "403", "permission")):
        return (
            "Похоже, проблема с API-ключом или доступом. Проверьте ключ "
            "(поддерживаются форматы `AIza...` и `AQ.A...`) и права ключа в Google AI Studio."
            f"\n\n**Детали:** {message[:700]}"
        )
    if "404" in low or "not found" in low:
        return (
            "Модель или endpoint не найден. Проверьте Base URL прокси и название модели "
            f"`{st.session_state.get('model', '')}` — прокси должен поддерживать эту модель."
            f"\n\n**Детали:** {message[:700]}"
        )
    if any(
        token in low
        for token in (
            "connect",
            "timeout",
            "timed out",
            "ssl",
            "dns",
            "resolve",
            "10061",
            "refused",
            "unreachable",
            "отверг",
            "не установлено",
        )
    ):
        return (
            "Не удалось соединиться с сервером. Проверьте интернет, Base URL прокси "
            "и что Cloudflare Worker запущен."
            f"\n\n**Детали:** {message[:700]}"
        )
    if any(token in low for token in ("quota", "429", "resource_exhausted", "rate limit")):
        return (
            "Исчерпана квота или превышен лимит запросов (429). Подождите немного и повторите."
            f"\n\n**Детали:** {message[:700]}"
        )
    return f"Ошибка при обращении к Gemini:\n\n{message[:1200]}"


def generate(
    client: genai.Client,
    model: str,
    contents,
    system_instruction: str,
    temperature: float = 0.7,
    placeholder=None,
) -> str:
    """Генерирует текст со стримингом и запасным нестриминговым вызовом."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
    )

    text_parts: list[str] = []
    if placeholder is not None:
        try:
            stream = client.models.generate_content_stream(
                model=model, contents=contents, config=config
            )
            for chunk in stream:
                piece = getattr(chunk, "text", None)
                if piece:
                    text_parts.append(piece)
                    placeholder.markdown("".join(text_parts) + " ▍")
            text = "".join(text_parts).strip()
            if text:
                placeholder.markdown(text)
                return text
        except Exception:  # noqa: BLE001 — прокси может не поддерживать стриминг
            if text_parts:
                placeholder.markdown("".join(text_parts))
                raise

    response = client.models.generate_content(
        model=model, contents=contents, config=config
    )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError(
            "Модель вернула пустой ответ. Попробуйте ещё раз или выберите другую модель."
        )
    if placeholder is not None:
        placeholder.markdown(text)
    return text


# ---------------------------------------------------------------------------
# Промпты
# ---------------------------------------------------------------------------
THEORY_SYSTEM = (
    "Ты — тренер студенческой сборной по математике и автор олимпиадных конспектов. "
    "Готовишь студентов к International Mathematics Competition (IMC). "
    "Отвечай по-русски, плотно и структурировано, без вводных фраз и воды. "
    "Все формулы оформляй в LaTeX: инлайн $...$ и выключные $$...$$. "
    "Следи, чтобы каждая формула была корректной и читалась в KaTeX."
)

PROBLEM_SYSTEM = (
    "Ты — составитель задач для International Mathematics Competition. "
    "Придумываешь оригинальные, математически корректные задачи с красивой идеей. "
    "Отвечай по-русски. Все формулы оформляй в LaTeX ($...$ и $$...$$)."
)

HINT_SYSTEM = (
    "Ты — внимательный наставник. Даёшь минимальные подсказки, которые помогают "
    "студенту самому найти решение. Никогда не раскрываешь решение целиком и не "
    "сообщаешь ответ. Отвечай по-русски, коротко."
)

SOLUTION_SYSTEM = (
    "Ты — строгий, но ясный преподаватель математики. Пишешь полные эталонные решения "
    "олимпиадных задач для студентов 1–2 курса. Каждый переход обоснован, никаких "
    "пропусков в логике. Отвечай по-русски, формулы в LaTeX ($...$ и $$...$$)."
)

JUDGE_SYSTEM = (
    "Ты строгий член жюри олимпиады IMC. Внимательно разбери рукописное решение на фото. "
    "Если решение верное — похвали и укажи, можно ли его упростить. Если есть ошибка или "
    "пробел в доказательстве — НЕ выдавай сразу готовое решение, а укажи точный шаг, где "
    "нарушена логика, и задай наводящий вопрос"
)


def theory_prompt(section: str, topic: str, context: str) -> str:
    if topic.strip():
        focus = (
            f"Конкретная тема внутри раздела: «{topic.strip()}». "
            "Не распыляйся на весь раздел — раскрой именно эту тему."
        )
    else:
        focus = "Дай обзор всего раздела на олимпиадном уровне."

    prompt = f"""Подготовь экспресс-выжимку теории для подготовки к IMC.

Раздел: «{section}».
{focus}

Структура ответа (Markdown, заголовки ###):
1. **Карта темы** — 5–8 ключевых понятий, каждое с определением в одну строку.
2. **Ключевые теоремы и факты** — 5–10 пунктов: формулировка + условия применимости.
3. **Формулы и оценки** — самое важное в LaTeX, с пояснением, когда применять.
4. **Два типовых олимпиадных приёма** — для каждого: суть, когда применять,
   мини-пример применения (не более 5 строк).
5. **Ловушки и типичные ошибки** — 3–5 пунктов.
6. **Что тренировать** — 3–5 конкретных типов задач.

Требования: насыщенный конспект без воды, но не учебник на 50 страниц.
Формулы только в LaTeX. Не используй HTML и таблицы."""
    return prompt + context_suffix(context)


def problem_prompt(section: str, level: str, context: str) -> str:
    guidance = LEVEL_GUIDANCE.get(level, "")
    prompt = f"""Придумай одну новую олимпиадную задачу для подготовки к IMC.

Раздел математики: «{section}».
Уровень: «{level}». {guidance}

Требования:
- Задача оригинальная, математически корректная, условие самодостаточное.
- Решается инструментами 1–2 курса, но требует идеи, а не механического счёта.
- Не копируй известную задачу дословно; можно взять классическую идею и изменить постановку.
- Формулировка — не более 120 слов, все формулы в LaTeX.
- Выведи ТОЛЬКО условие задачи. Без решения, ответа, подсказок и комментариев.
- Начни с заголовка `### Условие`, ниже — текст задачи."""
    return prompt + context_suffix(context)


def hint_prompt(problem: str, previous_hints: list[str]) -> str:
    previous = "\n".join(f"{i}. {hint}" for i, hint in enumerate(previous_hints, 1))
    prompt = f"""Задача:
{problem}

Студент застрял и просит подсказку.

Дай ОДНУ небольшую подсказку.
Правила:
- 2–4 предложения: наводящий вопрос или указание на первый шаг / идею.
- НЕ раскрывай ключевой трюк полностью, НЕ приводи решение и НЕ сообщай ответ.
- Не повторяй уже выданные подсказки.
- Закончи вопросом, который подтолкнёт студента к следующему шагу."""
    if previous:
        prompt += f"\n\nУже выданные подсказки (не повторяй их):\n{previous}"
    return prompt


def solution_prompt(problem: str, context: str) -> str:
    prompt = f"""Задача:
{problem}

Напиши полное эталонное решение.

Структура (Markdown):
### Идея
В 2–4 предложениях — ключевая идея и почему она работает.
### Решение
Пошагово, с обоснованием каждого перехода. Разбирай все случаи.
### Ответ
Явно сформулируй ответ (если он есть).
### Что проверяет задача
1–2 предложения о том, какой приём или факт здесь ключевой.

Пиши так, чтобы решение было понятно сильному первокурснику.
Формулы в LaTeX, без воды и без «очевидно»."""
    return prompt + context_suffix(context)


def judge_prompt(problem: str, context: str) -> str:
    prompt = f"""Условие задачи:
{problem}

На фото — рукописное решение студента (лист А4). Проверь его по инструкции.

Структура ответа (Markdown, по-русски):
1. **Что я вижу** — в 2–3 предложениях перескажи ход решения, чтобы показать,
   что ты правильно его прочитал.
2. **Вердикт** — «верно», «есть ошибка» или «пробел в доказательстве».
3. **Разбор** — если есть ошибка: точный шаг или строка, где нарушена логика,
   и почему; затем один наводящий вопрос. Готовое исправление не приводи.
4. **Как улучшить** — если решение верное: похвала и возможные упрощения;
   если неверное: что стоит перепроверить.
5. **Оценка** — от 0 до 10 по строгости жюри IMC, с одной строкой обоснования.

Не придумывай то, чего нет на фото. Если фото нечитаемо или обрезано — скажи об этом прямо."""
    return prompt + context_suffix(context)


# ---------------------------------------------------------------------------
# Авторизация
# ---------------------------------------------------------------------------
if not st.session_state.authenticated:
    _pad_left, _login_col, _pad_right = st.columns([1, 1.15, 1])
    with _login_col:
        st.title("🧮 IMC Trainer")
        st.caption(
            "Персональный тренажёр для подготовки к IMC. "
            "Введите пароль, чтобы открыть задачи и настройки."
        )
        with st.form("login_form"):
            entered_password = st.text_input(
                "Пароль",
                type="password",
                placeholder="Введите пароль",
                key="login_password",
            )
            login_submitted = st.form_submit_button(
                "Войти", type="primary", width="stretch"
            )
        if login_submitted:
            if hmac.compare_digest(
                entered_password.encode("utf-8"), APP_PASSWORD.encode("utf-8")
            ):
                st.session_state.authenticated = True
                st.session_state["_auth_password_snapshot"] = APP_PASSWORD
                st.session_state.login_attempts = 0
                st.rerun()
            else:
                st.session_state.login_attempts += 1
                time.sleep(min(0.4 * st.session_state.login_attempts, 2.0))
                st.error("Неверный пароль. Попробуйте ещё раз.")
    st.stop()

# ---------------------------------------------------------------------------
# Боковая панель
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧮 IMC Trainer")
    st.caption("International Mathematics Competition · персональный тренажёр")
    st.divider()

    st.markdown("#### 🔌 Подключение к Gemini")
    st.text_input(
        "Gemini API Key",
        type="password",
        key="api_key",
        placeholder="AIza... или AQ.A...",
        help=(
            "Берётся из st.secrets (GEMINI_API_KEY); изменения — только в этой сессии."
            if USING_SECRETS
            else "Сохраняется локально в config.json (файл добавлен в .gitignore)."
        ),
    )
    st.text_input(
        "Base URL (Cloudflare Proxy)",
        key="base_url",
        placeholder="https://your-worker.workers.dev",
        help="Оставьте пустым для прямого доступа к Google API. Слэш в конце можно не писать.",
    )
    st.selectbox("Модель", MODELS, key="model")

    api_key = st.session_state.api_key.strip()
    base_url = st.session_state.base_url.strip().rstrip("/")
    model = st.session_state.model

    # Автосохранение настроек: при любом изменении полей пишем config.json.
    current_config = {"api_key": api_key, "base_url": base_url, "model": model}
    if current_config != st.session_state.get("_config_snapshot"):
        if not USING_SECRETS:
            # Пишем поверх существующего config.json, чтобы не потерять пароль.
            save_config({**load_config(), **current_config})
        st.session_state["_config_snapshot"] = current_config

    if USING_SECRETS:
        st.caption(
            "☁️ Настройки взяты из `st.secrets`. Изменения в панели "
            "действуют только до перезагрузки страницы."
        )
    else:
        st.caption("Настройки автоматически сохраняются в `config.json`.")

    client = None
    if api_key:
        try:
            client = get_client(api_key, base_url)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не удалось создать клиент Gemini: {exc}")

    if st.button(
        "🔍 Проверить подключение",
        width="stretch",
        disabled=not api_key,
    ):
        with st.spinner("Проверяю подключение…"):
            try:
                test_client = get_client(api_key, base_url)
                response = test_client.models.generate_content(
                    model=model,
                    contents="Ответь ровно одним словом: OK",
                    config=types.GenerateContentConfig(
                        temperature=0, max_output_tokens=32
                    ),
                )
                answer = (response.text or "").strip()[:40] or "—"
                st.success(f"Подключение работает · ответ: {answer}")
            except Exception as exc:  # noqa: BLE001
                st.error(friendly_error(exc))

    st.divider()
    st.markdown("#### 🎯 Раздел математики")
    st.selectbox("Раздел", SECTIONS, key="section")
    section = st.session_state.section

    st.markdown("#### 📚 База знаний")
    book_files = list_books()
    if book_files:
        book_names = [path.name for path in book_files]
        st.session_state.selected_books = [
            name for name in st.session_state.selected_books if name in book_names
        ]
        st.multiselect(
            "Файлы в контексте (books/)",
            book_names,
            key="selected_books",
            placeholder="Выберите PDF / TXT / MD",
        )
        total_mb = sum(path.stat().st_size for path in book_files) / (1024 * 1024)
        st.caption(
            f"Найдено {len(book_files)} файл(ов) · {total_mb:.1f} МБ · "
            f"лимит контекста {fmt_int(MAX_CONTEXT_CHARS)} символов"
        )
        with st.expander("Список файлов"):
            for path in book_files:
                st.caption(f"• {path.name} — {path.stat().st_size / 1024:.0f} КБ")
        if st.button("🔄 Обновить список", width="stretch"):
            extract_book_text.clear()
            st.rerun()
    else:
        st.session_state.selected_books = []
        st.info(
            "Папка `books/` пуста. Положите туда PDF, TXT или MD — "
            "и они появятся в списке контекста."
        )

    st.divider()
    st.caption(f"Папка базы знаний: `{BOOKS_DIR}`")
    if USING_SECRETS:
        st.caption(
            "☁️ Streamlit Cloud: ключ, Base URL и пароль заданы в `st.secrets`. "
            "PDF читаются через pypdf; сканы без текстового слоя не распознаются."
        )
    else:
        st.caption(
            "Настройки подключения и пароль хранятся в `config.json`, "
            "прогресс — в `progress.json`. PDF читаются через pypdf; "
            "сканы без текстового слоя не распознаются."
        )
        st.caption(
            "⚠️ `config.json` содержит API-ключ и пароль в открытом виде: "
            "не публикуйте и не коммитьте его."
        )

    st.divider()
    if st.button("🚪 Выйти", width="stretch"):
        st.session_state.authenticated = False
        st.session_state["_auth_password_snapshot"] = None
        st.rerun()
    st.caption("🔒 Доступ защищён паролем из `config.json`.")

# ---------------------------------------------------------------------------
# Заголовок
# ---------------------------------------------------------------------------
st.title("🧮 IMC Trainer")
st.caption(
    "Экспресс-теория · задачи уровня IMC · проверка рукописных решений по фото. "
    f"Текущий раздел: **{section}**."
)
if not api_key:
    st.warning(
        "Введите **Gemini API Key** в боковой панели, чтобы генерировать материалы. "
        "Если используете Cloudflare-прокси, укажите и **Base URL**."
    )

# ---------------------------------------------------------------------------
# Вкладки
# ---------------------------------------------------------------------------
tab_theory, tab_practice, tab_check, tab_progress = st.tabs(
    [
        "Экспресс-выжимка теории",
        "Тренировка и задачи IMC",
        "Проверка решения по фото (А4)",
        "Мой прогресс и история",
    ]
)

# --------------------------- Вкладка 1: теория -----------------------------
with tab_theory:
    st.subheader("Экспресс-выжимка теории")
    st.caption(f"Раздел: **{section}** — меняется в боковой панели.")

    topic = st.text_input(
        "Уточнить тему (необязательно)",
        key="topic",
        placeholder="Например: теорема о среднем; жорданова форма; производящие функции…",
    )

    col_gen, col_clear = st.columns([1, 1])
    gen_theory = col_gen.button(
        "📝 Сгенерировать конспект",
        type="primary",
        width="stretch",
        disabled=client is None,
    )
    if col_clear.button("Очистить конспект", width="stretch"):
        st.session_state.theory = None

    theory_here = False
    if gen_theory and client is not None:
        paths = selected_book_paths()
        with st.spinner("Читаю материалы из books/…"):
            context, stats = build_context(paths)

        if context:
            with st.expander(
                f"📎 Контекст: {len(paths)} файл(ов), {fmt_int(len(context))} символов"
            ):
                for name, info in stats.items():
                    st.write(f"**{name}** — {info}")

        status_ph = st.empty()
        status_ph.caption("⏳ Генерирую конспект…")
        output_ph = st.empty()
        try:
            text = generate(
                client,
                model,
                theory_prompt(section, topic, context),
                THEORY_SYSTEM,
                temperature=0.55,
                placeholder=output_ph,
            )
            theory_id = add_history_item(
                {
                    "kind": "theory",
                    "section": section,
                    "topic": topic.strip(),
                    "text": text,
                }
            )
            st.session_state.theory = {
                "id": theory_id,
                "text": text,
                "section": section,
                "topic": topic.strip(),
            }
            theory_here = True
            status_ph.empty()
        except Exception as exc:  # noqa: BLE001
            status_ph.empty()
            st.error(friendly_error(exc))

    theory = st.session_state.theory
    if theory:
        if not theory.get("id"):
            # Конспект, сгенерированный до появления истории: сохраняем его.
            theory["id"] = add_history_item(
                {
                    "kind": "theory",
                    "section": theory["section"],
                    "topic": theory.get("topic", ""),
                    "text": theory["text"],
                }
            )
            st.session_state.theory = theory
        st.divider()
        meta = f"Раздел: **{theory['section']}**"
        if theory["topic"]:
            meta += f" · Тема: **{theory['topic']}**"
        st.caption(meta)
        if not theory_here:
            st.markdown(theory["text"])
        st.download_button(
            "⬇️ Скачать конспект (.md)",
            data=theory["text"],
            file_name="imc_theory.md",
            mime="text/markdown",
        )

# ------------------------- Вкладка 2: тренировка ----------------------------
with tab_practice:
    st.subheader("Тренировка и задачи IMC")

    col_level, col_make = st.columns([1.7, 1])
    with col_level:
        level = st.selectbox("Уровень", LEVELS, key="level")
    with col_make:
        st.write("")
        make_problem = st.button(
            "🎲 Сгенерировать задачу",
            type="primary",
            width="stretch",
            disabled=client is None,
        )
    st.caption(f"Раздел: **{section}** · Модель: `{model}`")

    if make_problem and client is not None:
        paths = selected_book_paths()
        with st.spinner("Читаю материалы из books/…"):
            context, _ = build_context(paths)
        with st.spinner("Придумываю задачу…"):
            try:
                problem_text = generate(
                    client,
                    model,
                    problem_prompt(section, level, context),
                    PROBLEM_SYSTEM,
                    temperature=0.9,
                )
                problem_id = add_history_item(
                    {
                        "kind": "problem",
                        "section": section,
                        "level": level,
                        "text": problem_text,
                        "solved": False,
                        "solved_at": None,
                        "hints": [],
                        "solution": None,
                    }
                )
                st.session_state.problem = {
                    "id": problem_id,
                    "text": problem_text,
                    "section": section,
                    "level": level,
                }
                st.session_state.hints = []
                st.session_state.solution = None
                st.session_state.review = None
                # Вкладка 3 ещё не отрисована — можно безопасно обновить её поле.
                st.session_state.check_problem_text = problem_text
            except Exception as exc:  # noqa: BLE001
                st.error(friendly_error(exc))

    problem = st.session_state.problem
    if not problem:
        st.info(
            "Выберите уровень и нажмите **«Сгенерировать задачу»**. "
            "Условие автоматически попадёт и во вкладку проверки решения."
        )
    else:
        if not problem.get("id"):
            # Задача, сгенерированная до появления истории: сохраняем её.
            problem["id"] = add_history_item(
                {
                    "kind": "problem",
                    "section": problem["section"],
                    "level": problem["level"],
                    "text": problem["text"],
                    "solved": False,
                    "solved_at": None,
                    "hints": st.session_state.hints,
                    "solution": st.session_state.solution,
                }
            )
            st.session_state.problem = problem

        with st.container(border=True):
            st.caption(f"🎯 {problem['section']} · {problem['level']}")
            st.markdown(problem["text"])

        problem_entry = find_history_item(problem.get("id"))
        problem_solved = bool(problem_entry and problem_entry.get("solved"))
        status_col, mark_col = st.columns([2.4, 1])
        with status_col:
            if problem_solved:
                st.success("✅ Задача отмечена решённой и учтена в прогрессе.")
            else:
                st.caption(
                    "Решили задачу? Отметьте её — она попадёт в счётчик прогресса."
                )
        with mark_col:
            if problem_solved:
                if st.button(
                    "Снять отметку", key="unmark_current_problem", width="stretch"
                ):
                    update_history_item(
                        problem.get("id"), solved=False, solved_at=None
                    )
                    st.rerun()
            else:
                if st.button(
                    "✅ Отметить решённой",
                    key="mark_current_problem",
                    width="stretch",
                ):
                    update_history_item(
                        problem.get("id"), solved=True, solved_at=now_iso()
                    )
                    st.rerun()

        btn_hint, btn_solution, btn_check = st.columns([1.15, 1.45, 1.0])
        want_hint = btn_hint.button(
            "💡 Дать небольшую подсказку",
            width="stretch",
            disabled=client is None,
        )
        want_solution = btn_solution.button(
            "📖 Показать полное эталонное решение",
            width="stretch",
            disabled=client is None,
        )
        to_check = btn_check.button(
            "📸 В проверку решения",
            width="stretch",
        )

        if to_check:
            st.session_state.check_problem_text = problem["text"]
            st.toast(
                "Условие перенесено во вкладку «Проверка решения по фото (А4)».",
                icon="📸",
            )

        if want_hint and client is not None:
            if len(st.session_state.hints) >= 3:
                st.toast(
                    "Три подсказки уже выданы — дальше лучше открыть эталонное решение.",
                    icon="💡",
                )
            else:
                with st.spinner("Формулирую подсказку…"):
                    try:
                        hint = generate(
                            client,
                            model,
                            hint_prompt(problem["text"], st.session_state.hints),
                            HINT_SYSTEM,
                            temperature=0.6,
                        )
                        new_hints = [*st.session_state.hints, hint]
                        st.session_state.hints = new_hints
                        update_history_item(problem.get("id"), hints=new_hints)
                    except Exception as exc:  # noqa: BLE001
                        st.error(friendly_error(exc))

        for index, hint in enumerate(st.session_state.hints, start=1):
            st.info(f"**Подсказка {index}.** {hint}", icon="💡")

        solution_area = st.container()
        solution_here = False
        if want_solution and client is not None:
            paths = selected_book_paths()
            with st.spinner("Читаю материалы из books/…"):
                context, _ = build_context(paths)
            with solution_area:
                st.markdown("#### 📖 Эталонное решение")
                status_ph = st.empty()
                status_ph.caption("⏳ Пишу решение…")
                output_ph = st.empty()
                try:
                    solution_text = generate(
                        client,
                        model,
                        solution_prompt(problem["text"], context),
                        SOLUTION_SYSTEM,
                        temperature=0.35,
                        placeholder=output_ph,
                    )
                    st.session_state.solution = solution_text
                    update_history_item(problem.get("id"), solution=solution_text)
                    solution_here = True
                    status_ph.empty()
                except Exception as exc:  # noqa: BLE001
                    status_ph.empty()
                    st.error(friendly_error(exc))

        if st.session_state.solution and not solution_here:
            with solution_area:
                st.markdown("#### 📖 Эталонное решение")
                st.markdown(st.session_state.solution)
                if st.button("Скрыть решение", key="hide_solution"):
                    st.session_state.solution = None
                    st.rerun()

# --------------------- Вкладка 3: проверка по фото --------------------------
with tab_check:
    st.subheader("Проверка решения по фото (А4)")
    st.caption(
        "Сфотографируйте рукописное решение целиком, при хорошем свете, без обрезанных краёв. "
        "Жюри разберёт фото и укажет на ошибку, не выдавая готовое решение."
    )

    col_sub, col_clear = st.columns([1.4, 1])
    if col_sub.button(
        "⬇️ Подставить задачу из вкладки 2",
        width="stretch",
        disabled=not st.session_state.problem,
    ):
        st.session_state.check_problem_text = st.session_state.problem["text"]
        st.rerun()
    if col_clear.button("Очистить проверку", width="stretch"):
        st.session_state.review = None

    problem_text = st.text_area(
        "Условие задачи",
        key="check_problem_text",
        height=150,
        placeholder="Вставьте условие задачи или подставьте текущую задачу из вкладки 2…",
    )

    uploaded = st.file_uploader(
        "Фото рукописного решения (jpg, png, webp)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
    )

    image: Image.Image | None = None
    if uploaded is not None:
        try:
            image = Image.open(io.BytesIO(uploaded.getvalue()))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
            st.image(
                image,
                caption=f"{uploaded.name} · {image.width}×{image.height} px",
                width="stretch",
            )
        except Exception:  # noqa: BLE001
            st.error("Не удалось открыть изображение. Попробуйте JPG или PNG.")
            image = None

    ready = client is not None and image is not None and bool(problem_text.strip())
    check_solution = st.button(
        "✅ Проверить моё решение",
        type="primary",
        width="stretch",
        disabled=not ready,
    )
    if not ready:
        missing = []
        if client is None:
            missing.append("API-ключ")
        if image is None:
            missing.append("фото решения")
        if not problem_text.strip():
            missing.append("условие задачи")
        st.caption("Для проверки нужно добавить: " + ", ".join(missing) + ".")

    review_area = st.container()
    review_here = False
    if check_solution and ready:
        st.session_state.review = None
        paths = selected_book_paths()
        with st.spinner("Читаю материалы из books/…"):
            context, _ = build_context(paths, budget=20_000)

        with review_area:
            st.markdown("#### 🧑‍⚖️ Разбор решения")
            status_ph = st.empty()
            status_ph.caption("⏳ Читаю фото и проверяю решение…")
            output_ph = st.empty()
            try:
                review_text = generate(
                    client,
                    model,
                    [judge_prompt(problem_text.strip(), context), image],
                    JUDGE_SYSTEM,
                    temperature=0.2,
                    placeholder=output_ph,
                )
                linked_problem = st.session_state.problem
                linked_id = None
                review_section = section
                if (
                    linked_problem
                    and linked_problem.get("text", "").strip() == problem_text.strip()
                ):
                    linked_id = linked_problem.get("id")
                    review_section = linked_problem.get("section", section)

                review_id = add_history_item(
                    {
                        "kind": "review",
                        "section": review_section,
                        "problem": problem_text.strip(),
                        "text": review_text,
                        "model": model,
                        "problem_id": linked_id,
                    }
                )
                st.session_state.review = {
                    "id": review_id,
                    "text": review_text,
                    "model": model,
                    "problem": problem_text.strip(),
                    "section": review_section,
                    "problem_id": linked_id,
                }
                review_here = True
                status_ph.empty()
            except Exception as exc:  # noqa: BLE001
                status_ph.empty()
                st.error(friendly_error(exc))

    review = st.session_state.review
    if review and not review.get("id"):
        # Проверка, выполненная до появления истории: сохраняем её.
        linked_problem = st.session_state.problem
        linked_id = None
        if (
            linked_problem
            and linked_problem.get("text", "").strip() == review.get("problem", "").strip()
        ):
            linked_id = linked_problem.get("id")
        review_id = add_history_item(
            {
                "kind": "review",
                "section": review.get("section", section),
                "problem": review.get("problem", ""),
                "text": review["text"],
                "model": review.get("model", model),
                "problem_id": linked_id,
            }
        )
        review["id"] = review_id
        review.setdefault("section", section)
        review.setdefault("problem_id", linked_id)
        st.session_state.review = review

    if review and not review_here:
        with review_area:
            st.markdown("#### 🧑‍⚖️ Разбор решения")
            st.caption(f"Модель: `{review['model']}`")
            st.markdown(review["text"])
            if st.button("Скрыть разбор", key="hide_review"):
                st.session_state.review = None
                st.rerun()

    if review and review.get("problem_id"):
        linked_entry = find_history_item(review["problem_id"])
        if linked_entry and not linked_entry.get("solved"):
            if st.button(
                "✅ Отметить связанную задачу решённой",
                key="mark_from_review",
                width="stretch",
            ):
                update_history_item(
                    review["problem_id"], solved=True, solved_at=now_iso()
                )
                st.rerun()
        elif linked_entry:
            st.caption("✅ Связанная задача уже отмечена решённой.")

# --------------------- Вкладка 4: прогресс и история ------------------------
with tab_progress:
    st.subheader("Мой прогресс и история")
    st.caption(
        "Все сгенерированные конспекты, задачи и проверки сохраняются в `progress.json` "
        "и переживают перезапуск приложения."
    )

    progress = load_progress()
    items = progress["items"]
    stats = progress_stats(items)
    solved_total = sum(values["solved"] for values in stats.values())
    problems_total = sum(values["total"] for values in stats.values())
    theory_total = sum(1 for item in items if item.get("kind") == "theory")
    review_total = sum(1 for item in items if item.get("kind") == "review")

    metric_solved, metric_problems, metric_theory, metric_reviews = st.columns(4)
    metric_solved.metric(
        "Решено задач", solved_total, help="Задачи, отмеченные как решённые."
    )
    metric_problems.metric("Всего задач", problems_total)
    metric_theory.metric("Конспектов", theory_total)
    metric_reviews.metric("Проверок решений", review_total)

    st.markdown("#### Решённые задачи по разделам")
    section_rows = []
    for section_name in SECTIONS:
        section_stats = stats.get(section_name, {"solved": 0, "total": 0})
        total = section_stats["total"]
        progress_percent = (
            f"{section_stats['solved'] / total:.0%}" if total else "—"
        )
        section_rows.append(
            {
                "Раздел": section_name,
                "Решено": section_stats["solved"],
                "Всего задач": total,
                "Прогресс": progress_percent,
            }
        )
    st.table(section_rows, hide_index=True, width="stretch")

    st.divider()
    st.markdown("#### История")
    filter_kind, filter_section = st.columns(2)
    kind_label = filter_kind.selectbox(
        "Тип записи", ["Все", "Задачи", "Конспекты", "Проверки"], key="hist_kind"
    )
    section_label = filter_section.selectbox(
        "Раздел", ["Все разделы", *SECTIONS], key="hist_section"
    )
    search = st.text_input(
        "Поиск по содержимому",
        key="hist_search",
        placeholder="Например: производящие функции, жорданова форма…",
    )

    kind_map = {"Задачи": "problem", "Конспекты": "theory", "Проверки": "review"}
    filtered: list[dict] = []
    for entry in sorted(
        items, key=lambda item: item.get("created_at", ""), reverse=True
    ):
        if kind_label != "Все" and entry.get("kind") != kind_map.get(kind_label):
            continue
        if section_label != "Все разделы" and entry.get("section") != section_label:
            continue
        if search:
            parts = [
                entry.get("text", ""),
                entry.get("problem", ""),
                entry.get("topic", ""),
                entry.get("section", ""),
                entry.get("level", ""),
                entry.get("solution") or "",
                " ".join(entry.get("hints") or []),
            ]
            haystack = " ".join(str(part) for part in parts).casefold()
            if search.casefold() not in haystack:
                continue
        filtered.append(entry)

    if not items:
        st.info(
            "История пока пуста. Сгенерируйте конспект или задачу — "
            "запись появится здесь автоматически."
        )
    elif not filtered:
        st.info("По выбранным фильтрам ничего не найдено.")
    else:
        limit = st.session_state.history_limit
        for entry in filtered[:limit]:
            icon, kind_name = KIND_META.get(entry.get("kind"), ("📄", "Запись"))
            date_label = format_datetime(entry.get("created_at", ""))
            title = history_entry_title(entry)
            with st.expander(
                f"{icon} {date_label} · {entry.get('section', '—')} · {title}"
            ):
                st.caption(
                    f"{kind_name} · {date_label} · раздел: {entry.get('section', '—')}"
                )

                if entry.get("kind") == "theory":
                    if entry.get("topic"):
                        st.markdown(f"**Тема:** {entry['topic']}")
                    st.markdown(entry.get("text", ""))

                elif entry.get("kind") == "problem":
                    if entry.get("level"):
                        st.markdown(f"**Уровень:** {entry['level']}")
                    st.markdown(entry.get("text", ""))

                    hints = entry.get("hints") or []
                    if hints:
                        st.markdown("**Подсказки**")
                        for hint_index, hint in enumerate(hints, start=1):
                            st.markdown(f"{hint_index}. {hint}")

                    if entry.get("solution"):
                        show_solution = st.toggle(
                            "Показать эталонное решение",
                            key=f"hist_solution_{entry['id']}",
                        )
                        if show_solution:
                            st.markdown(entry["solution"])

                    if entry.get("solved"):
                        st.success("✅ Решена")
                        if st.button(
                            "Снять отметку", key=f"hist_unsolve_{entry['id']}"
                        ):
                            update_history_item(
                                entry["id"], solved=False, solved_at=None
                            )
                            st.rerun()
                    else:
                        if st.button(
                            "✅ Отметить решённой", key=f"hist_solve_{entry['id']}"
                        ):
                            update_history_item(
                                entry["id"], solved=True, solved_at=now_iso()
                            )
                            st.rerun()

                elif entry.get("kind") == "review":
                    if entry.get("model"):
                        st.markdown(f"**Модель:** `{entry['model']}`")
                    st.markdown("**Условие:**")
                    st.markdown(entry.get("problem", "—"))
                    st.markdown("**Разбор:**")
                    st.markdown(entry.get("text", ""))
                    if entry.get("problem_id"):
                        linked = find_history_item(entry["problem_id"])
                        if linked:
                            linked_status = (
                                "✅ решена" if linked.get("solved") else "не отмечена решённой"
                            )
                            st.caption(f"Связанная задача: {linked_status}")
                else:
                    st.json(entry)

        if len(filtered) > limit:
            if st.button("Показать ещё", key="history_more", width="stretch"):
                st.session_state.history_limit = limit + HISTORY_PAGE_SIZE
                st.rerun()

    st.divider()
    action_download, action_clear = st.columns(2)
    action_download.download_button(
        "⬇️ Скачать историю (JSON)",
        data=json.dumps(progress, ensure_ascii=False, indent=2),
        file_name="imc_progress.json",
        mime="application/json",
        width="stretch",
    )
    if action_clear.button("🧹 Очистить историю", width="stretch"):
        st.session_state.confirm_clear_history = True

    if st.session_state.get("confirm_clear_history"):
        st.warning("Удалить всю историю? Это действие необратимо.")
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button("Да, удалить всё", type="primary", width="stretch"):
            clear_history()
            st.session_state.confirm_clear_history = False
            st.session_state.history_limit = HISTORY_PAGE_SIZE
            st.rerun()
        if cancel_col.button("Отмена", width="stretch"):
            st.session_state.confirm_clear_history = False
            st.rerun()

# ---------------------------------------------------------------------------
# Подвал
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "IMC Trainer · локальное приложение. Запросы уходят только в выбранный Gemini API "
    "(напрямую или через ваш Cloudflare-прокси)."
)
