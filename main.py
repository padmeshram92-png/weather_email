#!/usr/bin/env python3
"""
Weather Agent - single run, built for GitHub Actions
----------------------------------------------------
Flow (one run, no console input):
  1. Read settings from environment variables (GitHub Secrets / Variables)
  2. Fetch weather from Open-Meteo for the given latitude/longitude
  3. Fetch top 2 Indian news + top 2 international news from GDELT (free, no key needed)
  4. Ask Groq for weather advice (checks model is active, else uses fallback model)
     -> if Groq fails completely, built-in rule-based precautions are used
  5. Email the report through Gmail SMTP

Required environment variables (set as GitHub Secrets):
  GROQ_API_KEY         Groq API key (optional; without it rule-based advice is used)
  GMAIL_USER           your Gmail address
  GMAIL_APP_PASSWORD   16-character Gmail App Password
  MAIL_TO              recipients, comma separated (optional, defaults to GMAIL_USER)

Optional environment variables (GitHub Variables or Secrets):
  LOCATION_NAME        default: Coimbatore
  LATITUDE             default: 11.0168
  LONGITUDE            default: 76.9558
  GROQ_MODELS          comma separated model list, first = preferred, rest = fallbacks
  NEWS_COUNT           stories per section, default: 2
  GDELT_INDIA_QUERY    GDELT search query for Indian news (has a sensible default)
  GDELT_WORLD_QUERY    GDELT search query for international news (has a sensible default)
  GDELT_TIMESPAN       how far back to look, default: 24h (examples: 6h, 24h, 3d)
"""

import html
import os
import re
import smtplib
import ssl
import sys
import time
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import requests
from dotenv import load_dotenv

# Load local settings from .env so they take effect even if an older value is
# already set in the local shell. GitHub Actions still works without a .env file.
load_dotenv(override=True)

# --------------------------------------------------------------------------- #
# Configuration (all from environment variables)
# --------------------------------------------------------------------------- #


def env(name: str, default: str = "") -> str:
    """GitHub passes unset secrets as empty strings, so treat empty as missing."""
    return (os.getenv(name) or "").strip() or default


GROQ_API_KEY = env("GROQ_API_KEY")
GROQ_BASE = "https://api.groq.com/openai/v1"

# First model is preferred; the rest are fallbacks in order.
DEFAULT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "gemma2-9b-it",
]
MODEL_CHAIN = [m.strip() for m in env("GROQ_MODELS").split(",") if m.strip()] or DEFAULT_MODELS

GMAIL_USER = env("GMAIL_USER")
GMAIL_APP_PASSWORD = env("GMAIL_APP_PASSWORD").replace(" ", "")
MAIL_TO = [m.strip() for m in env("MAIL_TO", GMAIL_USER).split(",") if m.strip()]
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587  # STARTTLS

LOCATION_NAME = env("LOCATION_NAME", "Coimbatore")
LATITUDE = env("LATITUDE", "11.0168")
LONGITUDE = env("LONGITUDE", "76.9558")
NEWS_COUNT = int(env("NEWS_COUNT", "2"))

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HTTP_TIMEOUT = 20

# GDELT DOC 2.0 API (free, no API key). Docs: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_TIMESPAN = env("GDELT_TIMESPAN", "24h")
# India: English-language articles published by Indian outlets.
GDELT_INDIA_QUERY = env("GDELT_INDIA_QUERY", "india sourcecountry:india sourcelang:english")
# International: English-language world news, excluding Indian outlets.
GDELT_WORLD_QUERY = env("GDELT_WORLD_QUERY",
                        "(world OR global OR international) sourcelang:english -sourcecountry:india")
GDELT_GAP_SECONDS = 6  # GDELT asks for at most one request every 5 seconds

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def fmt(value, unit: str = "") -> str:
    return "n/a" if value is None else f"{value}{unit}"


# --------------------------------------------------------------------------- #
# 1. Weather (Open-Meteo)
# --------------------------------------------------------------------------- #
def fetch_weather(lat: float, lon: float) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "apparent_temperature",
            "precipitation", "weather_code", "wind_speed_10m", "wind_gusts_10m",
        ]),
        "daily": ",".join([
            "weather_code", "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "precipitation_probability_max",
            "uv_index_max", "wind_speed_10m_max",
        ]),
        "timezone": "auto",
        "forecast_days": 2,
    }
    r = requests.get(OPEN_METEO_URL, params=params, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return r.json()


def summarize_weather(location: str, data: dict) -> dict:
    cur = data["current"]
    day = data["daily"]
    prob = day["precipitation_probability_max"][0] or 0
    rain = day["precipitation_sum"][0] or 0
    return {
        "location": location,
        "time": cur.get("time"),
        "timezone": data.get("timezone"),
        "condition": WMO_CODES.get(cur.get("weather_code"), "Unknown"),
        "temp_c": cur.get("temperature_2m"),
        "feels_like_c": cur.get("apparent_temperature"),
        "humidity_pct": cur.get("relative_humidity_2m"),
        "precip_now_mm": cur.get("precipitation"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "gust_kmh": cur.get("wind_gusts_10m"),
        "today_condition": WMO_CODES.get(day["weather_code"][0], "Unknown"),
        "today_max_c": day["temperature_2m_max"][0],
        "today_min_c": day["temperature_2m_min"][0],
        "today_rain_mm": day["precipitation_sum"][0],
        "today_rain_prob_pct": day["precipitation_probability_max"][0],
        "today_uv_max": day["uv_index_max"][0],
        "today_wind_max_kmh": day["wind_speed_10m_max"][0],
        "tomorrow_condition": WMO_CODES.get(day["weather_code"][1], "Unknown"),
        "tomorrow_max_c": day["temperature_2m_max"][1],
        "tomorrow_min_c": day["temperature_2m_min"][1],
        "tomorrow_rain_prob_pct": day["precipitation_probability_max"][1],
        "umbrella_needed": "Yes" if (prob >= 40 or rain >= 1) else "No",
    }


# --------------------------------------------------------------------------- #
# 2. Rule-based precautions (weather only, used if Groq is unavailable)
# --------------------------------------------------------------------------- #
def rule_based_precautions(w: dict) -> list:
    tips = []
    prob = w.get("today_rain_prob_pct") or 0
    rain = w.get("today_rain_mm") or 0
    uv = w.get("today_uv_max") or 0
    tmax = w.get("today_max_c") or 0
    tmin = w.get("today_min_c") or 0
    feels = w.get("feels_like_c") or 0
    wind = max(w.get("today_wind_max_kmh") or 0, w.get("gust_kmh") or 0)
    hum = w.get("humidity_pct") or 0
    cond = ((w.get("condition") or "") + " " + (w.get("today_condition") or "")).lower()

    if prob >= 40 or rain >= 1:
        tips.append(f"Umbrella needed: rain is likely today ({prob}% chance, about {rain} mm). "
                    "Carry an umbrella or raincoat.")
    elif prob >= 20:
        tips.append(f"Keep a compact umbrella handy, there is a {prob}% chance of rain.")
    else:
        tips.append("No umbrella needed for rain today.")

    if rain >= 10 or "heavy" in cond or "violent" in cond:
        tips.append("Heavy rain expected: wear waterproof clothing and footwear, and limit outdoor activity.")
    if "thunder" in cond:
        tips.append("Thunderstorm risk: stay indoors during lightning and avoid open fields and tall trees.")
    if uv >= 8:
        tips.append(f"Very high UV ({uv}): use SPF 30+ sunscreen, sunglasses and a hat; avoid direct sun 11am-4pm.")
    elif uv >= 6:
        tips.append(f"High UV ({uv}): apply sunscreen and wear sunglasses or a cap outdoors.")
    elif uv >= 3:
        tips.append(f"Moderate UV ({uv}): sunscreen recommended for long outdoor time.")
    if tmax >= 35 or feels >= 38:
        tips.append("Heat alert: drink plenty of water, wear light cotton clothes, avoid strenuous "
                    "outdoor work at midday and watch for signs of heat stroke.")
    elif tmax >= 30:
        tips.append("Warm day: stay hydrated and take breaks in the shade.")
    if tmin <= 5:
        tips.append("Cold conditions: wear warm layers, gloves and a cap, especially morning and night.")
    if wind >= 40:
        tips.append(f"Strong wind (up to {wind} km/h): secure loose objects and avoid outdoor activity in open areas.")
    if hum >= 85 and tmax >= 28:
        tips.append("High humidity: it will feel sticky; wear breathable clothing and drink fluids.")
    if "fog" in cond:
        tips.append("Foggy conditions: visibility is low outdoors, wear bright or reflective clothing.")
    if "snow" in cond:
        tips.append("Snow: dress in warm layers and wear non-slip footwear.")
    return tips


# --------------------------------------------------------------------------- #
# 3. News (GDELT DOC 2.0 API, top N per section)
# --------------------------------------------------------------------------- #
def _clean(text: str, limit: int = 220) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(re.sub(r"\s+", " ", text)).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _gdelt_articles(query: str, maxrecords: int) -> list:
    """Call GDELT with retries. Returns a list of article dicts (may be empty)."""
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": maxrecords,
        "sort": "hybridrel",       # relevance + popularity
        "timespan": GDELT_TIMESPAN,
    }
    headers = {"User-Agent": "Mozilla/5.0 (weather-agent)"}
    for attempt in range(1, 4):
        try:
            r = requests.get(GDELT_URL, params=params, headers=headers, timeout=30)
            if r.status_code == 429:
                log(f"GDELT rate limit hit (attempt {attempt}/3), waiting 10s.")
                time.sleep(10)
                continue
            r.raise_for_status()
            try:
                data = r.json()
            except ValueError:
                # GDELT sometimes answers 200 with a plain-text error message
                log(f"GDELT returned non-JSON (attempt {attempt}/3): {r.text[:150]!r}")
                time.sleep(GDELT_GAP_SECONDS)
                continue
            return data.get("articles") or []
        except Exception as e:
            log(f"GDELT request failed (attempt {attempt}/3): {e}")
            time.sleep(GDELT_GAP_SECONDS)
    return []


def fetch_news(query: str, count: int) -> list:
    """Top `count` unique stories for a GDELT query: [{title, link, source}]."""
    articles = _gdelt_articles(query, max(count * 8, 20))
    candidates, seen_titles = [], set()
    for a in articles:
        title = _clean(a.get("title") or "", 160)
        link = (a.get("url") or "").strip()
        key = re.sub(r"\W+", " ", title.lower()).strip()
        if not title or not link.startswith(("http://", "https://")) or key in seen_titles:
            continue
        seen_titles.add(key)
        candidates.append({"title": title, "link": link, "source": (a.get("domain") or "").strip() or "unknown"})

    # Prefer different outlets first, then fill up with the rest (keeps GDELT's ranking order).
    picked, used_domains = [], set()
    for c in candidates:
        if c["source"] not in used_domains:
            picked.append(c)
            used_domains.add(c["source"])
        if len(picked) == count:
            return picked
    for c in candidates:
        if c not in picked:
            picked.append(c)
        if len(picked) == count:
            break
    return picked


# --------------------------------------------------------------------------- #
# 4. Groq: model health check + fallback
# --------------------------------------------------------------------------- #
def _groq_headers() -> dict:
    return {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}


def get_active_groq_models() -> set:
    r = requests.get(f"{GROQ_BASE}/models", headers=_groq_headers(), timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    return {m["id"] for m in r.json().get("data", []) if m.get("active", True)}


def pick_models() -> list:
    """Ordered list of models to try; active ones from MODEL_CHAIN come first."""
    try:
        active = get_active_groq_models()
    except Exception as e:
        log(f"Could not verify model status ({e}). Trying the chain in order.")
        return list(MODEL_CHAIN)

    usable = [m for m in MODEL_CHAIN if m in active]
    if not usable:
        log("None of the configured models are active. Check GROQ_MODELS.")
        return list(MODEL_CHAIN)
    if usable[0] != MODEL_CHAIN[0]:
        log(f"Preferred model '{MODEL_CHAIN[0]}' is NOT active. Using fallback '{usable[0]}'.")
    else:
        log(f"Model '{usable[0]}' is active.")
    return usable


def build_prompt(weather: dict) -> str:
    return (
        "You are a helpful weather assistant. Using ONLY the weather data below, write a short, "
        "friendly update in plain text with:\n"
        "1) A 2-line summary.\n"
        "2) 'Umbrella needed?' answered Yes or No with a one-line reason "
        "(follow the umbrella_needed field).\n"
        "3) 4-6 practical precautions as '-' bullets covering clothing, sun protection, "
        "heat or cold, wind, health and outdoor activity.\n"
        "4) A one-line outlook for tomorrow.\n"
        "Rules: no markdown symbols (no ** or #), use '-' for bullets, do not give travel, "
        "driving or commute advice, do not mention news, and do not invent data that is not provided.\n\n"
        f"Weather data: {weather}"
    )


def groq_advice(weather: dict) -> tuple:
    """Returns (advice_text, model_used). Raises if every model fails."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")

    last_err = None
    for model in pick_models():
        try:
            r = requests.post(
                f"{GROQ_BASE}/chat/completions",
                headers=_groq_headers(),
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You give concise, accurate weather precautions."},
                        {"role": "user", "content": build_prompt(weather)},
                    ],
                    "temperature": 0.4,
                    "max_tokens": 700,
                },
                timeout=60,
            )
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"].strip()
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if text:
                    return text, model
                last_err = f"{model}: empty response"
            else:
                last_err = f"{model}: HTTP {r.status_code} {r.text[:200]}"
            log(f"Model failed -> {last_err}. Trying next fallback...")
        except Exception as e:
            last_err = f"{model}: {e}"
            log(f"Model error -> {last_err}. Trying next fallback...")
    raise RuntimeError(f"All Groq models failed. Last error: {last_err}")


# --------------------------------------------------------------------------- #
# 5. Report builders (plain text + HTML)
# --------------------------------------------------------------------------- #
def weather_rows(w: dict, lat: str, lon: str) -> list:
    return [
        ("Location", w["location"]),
        ("Coordinates", f"{lat}, {lon}"),
        ("Local time", f"{fmt(w['time'])} ({fmt(w['timezone'])})"),
        ("Current", f"{w['condition']}, {fmt(w['temp_c'], '°C')} (feels like {fmt(w['feels_like_c'], '°C')})"),
        ("Humidity", fmt(w["humidity_pct"], "%")),
        ("Wind", f"{fmt(w['wind_kmh'], ' km/h')} (gusts {fmt(w['gust_kmh'], ' km/h')})"),
        ("Today", f"{w['today_condition']}, {fmt(w['today_min_c'], '°C')} to {fmt(w['today_max_c'], '°C')}"),
        ("Rain today", f"{fmt(w['today_rain_prob_pct'], '%')} chance, {fmt(w['today_rain_mm'], ' mm')} expected"),
        ("UV maximum", fmt(w["today_uv_max"])),
        ("Umbrella needed", w["umbrella_needed"]),
        ("Tomorrow", f"{w['tomorrow_condition']}, {fmt(w['tomorrow_min_c'], '°C')} to {fmt(w['tomorrow_max_c'], '°C')}"),
        ("Tomorrow rain", f"{fmt(w['tomorrow_rain_prob_pct'], '%')} chance"),
    ]


def build_text(location: str, rows: list, advice_title: str, advice: str, news: list) -> str:
    lw = max(len("Weather details"), *(len(a) for a, _ in rows))
    vw = max(len("Report"), *(len(str(b)) for _, b in rows))
    border = f"+{'-' * (lw + 2)}+{'-' * (vw + 2)}+"
    lines = [f"WEATHER UPDATE - {location}", border,
             f"| {'Weather details'.ljust(lw)} | {'Report'.ljust(vw)} |", border]
    lines += [f"| {a.ljust(lw)} | {str(b).ljust(vw)} |" for a, b in rows]
    lines += [border, "", advice_title, "", advice, ""]

    for heading, source, items in news:
        lines.append(f"{heading}" + (f" (source: {source})" if source else ""))
        lines.append("")
        if not items:
            lines += ["- News is unavailable right now.", ""]
            continue
        for i, it in enumerate(items, 1):
            lines.append(f"{i}. {it['title']} ({it['source']})")
            lines.append(f"   {it['link']}")
        lines.append("")
    return "\n".join(lines)


def build_html(location: str, rows: list, advice_title: str, advice: str, news: list) -> str:
    e = html.escape
    h2 = ("margin:28px 0 12px;padding-bottom:8px;border-bottom:1px solid #e5eaf0;"
          "font-size:18px;color:#12304a;")
    parts = [
        "<html><body style='margin:0;padding:28px 12px;background:#f3f6fa;"
        "font-family:Arial,Helvetica,sans-serif;color:#1f2937;'>",
        "<div style='max-width:680px;margin:0 auto;background:#ffffff;border-radius:12px;"
        "padding:32px 36px;box-shadow:0 2px 10px rgba(15,23,42,.08);'>",
        f"<h1 style='margin:0 0 8px;font-size:24px;color:#12304a;'>WEATHER UPDATE - {e(location)}</h1>",
        "<table style='width:100%;border-collapse:collapse;margin:20px 0 28px;'>",
        "<tr><th style='text-align:left;padding:13px 16px;background:#eaf1f8;"
        "border-bottom:2px solid #d7e1ec;font-size:14px;'>Weather details</th>"
        "<th style='text-align:left;padding:13px 16px;background:#eaf1f8;"
        "border-bottom:2px solid #d7e1ec;font-size:14px;'>Report</th></tr>",
    ]
    td = "padding:13px 16px;border-bottom:1px solid #e5eaf0;vertical-align:top;line-height:1.5;font-size:14px;"
    for a, b in rows:
        parts.append(f"<tr><td style='{td}'>{e(a)}</td><td style='{td}'>{e(str(b))}</td></tr>")
    parts.append("</table>")

    parts.append(f"<h2 style='{h2}'>{e(advice_title)}</h2>")
    in_list = False
    for line in advice.splitlines():
        s = line.strip()
        if s.startswith("-"):
            if not in_list:
                parts.append("<ul style='margin:8px 0 20px;padding-left:24px;line-height:1.7;'>")
                in_list = True
            parts.append(f"<li style='padding:3px 0;'>{e(s[1:].strip())}</li>")
            continue
        if in_list:
            parts.append("</ul>")
            in_list = False
        if s:
            parts.append(f"<p style='margin:8px 0;line-height:1.65;'>{e(s)}</p>")
    if in_list:
        parts.append("</ul>")

    for heading, source, items in news:
        title = heading + (f" · {source}" if source else "")
        parts.append(f"<h2 style='{h2}'>{e(title)}</h2>")
        if not items:
            parts.append("<p style='margin:8px 0;color:#6b7280;'>News is unavailable right now.</p>")
            continue
        for it in items:
            parts.append(
                "<div style='margin:0 0 16px;'>"
                f"<a href='{e(it['link'], quote=True)}' style='font-size:15px;font-weight:bold;"
                f"color:#0b5cad;text-decoration:none;'>{e(it['title'])}</a>"
                + f"<div style='margin-top:4px;font-size:13px;color:#6b7280;'>{e(it['source'])}</div>"
                + "</div>"
            )

    parts.append("</div></body></html>")
    return "".join(parts)


# --------------------------------------------------------------------------- #
# 6. Gmail SMTP
# --------------------------------------------------------------------------- #
def send_mail(subject: str, text_body: str, html_body: str) -> None:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = GMAIL_USER
    msg["To"] = ", ".join(MAIL_TO)
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as s:
        s.ehlo()
        s.starttls(context=ssl.create_default_context())
        s.ehlo()
        s.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        s.sendmail(GMAIL_USER, MAIL_TO, msg.as_string())


# --------------------------------------------------------------------------- #
# 7. Main (single run)
# --------------------------------------------------------------------------- #
def validate_config() -> tuple:
    problems = []
    try:
        lat = float(LATITUDE)
        lon = float(LONGITUDE)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            problems.append("LATITUDE must be -90..90 and LONGITUDE must be -180..180.")
    except ValueError:
        problems.append("LATITUDE and LONGITUDE must be numbers.")
        lat = lon = 0.0

    if not GMAIL_USER or not EMAIL_RE.match(GMAIL_USER):
        problems.append("GMAIL_USER is missing or not a valid email address.")
    if not GMAIL_APP_PASSWORD:
        problems.append("GMAIL_APP_PASSWORD is missing.")
    bad = [m for m in MAIL_TO if not EMAIL_RE.match(m)]
    if not MAIL_TO or bad:
        problems.append("MAIL_TO is empty or contains an invalid address.")
    if NEWS_COUNT < 1:
        problems.append("NEWS_COUNT must be 1 or more.")

    if problems:
        for p in problems:
            log(f"CONFIG ERROR: {p}")
        sys.exit(1)
    return lat, lon


def main() -> None:
    lat, lon = validate_config()
    log(f"Weather job for {LOCATION_NAME} ({lat}, {lon})")

    # Weather
    try:
        weather = summarize_weather(LOCATION_NAME, fetch_weather(lat, lon))
    except Exception as e:
        log(f"Weather fetch failed: {e}")
        sys.exit(1)

    # News
    india_items = fetch_news(GDELT_INDIA_QUERY, NEWS_COUNT)
    time.sleep(GDELT_GAP_SECONDS)  # stay under GDELT's rate limit between the two calls
    world_items = fetch_news(GDELT_WORLD_QUERY, NEWS_COUNT)
    india_src = "GDELT" if india_items else ""
    world_src = "GDELT" if world_items else ""
    news = [
        (f"TOP {NEWS_COUNT} INDIAN NEWS", india_src, india_items),
        (f"TOP {NEWS_COUNT} INTERNATIONAL NEWS", world_src, world_items),
    ]

    # Advice
    try:
        advice, model = groq_advice(weather)
        advice_title = f"AI ADVICE (model: {model})"
    except Exception as e:
        log(f"AI advice unavailable ({e}). Using rule-based precautions.")
        advice = "\n".join(f"- {t}" for t in rule_based_precautions(weather))
        advice_title = "PRECAUTIONS (rule-based, AI unavailable)"

    # Report
    rows = weather_rows(weather, LATITUDE, LONGITUDE)
    text_body = build_text(LOCATION_NAME, rows, advice_title, advice, news)
    html_body = build_html(LOCATION_NAME, rows, advice_title, advice, news)
    umbrella = "Umbrella needed" if weather["umbrella_needed"] == "Yes" else "No umbrella needed"
    subject = (f"Weather {LOCATION_NAME}: {weather['today_condition']}, "
               f"{fmt(weather['today_max_c'], '°C')} | {umbrella}")

    print("\n" + "=" * 60)
    print(subject)
    print("=" * 60)
    print(text_body)

    # Email
    try:
        send_mail(subject, text_body, html_body)
        log(f"Email sent to {len(MAIL_TO)} recipient(s).")
    except smtplib.SMTPAuthenticationError:
        log("Email failed: Gmail rejected the login. Check GMAIL_USER and the App Password.")
        sys.exit(1)
    except Exception as e:
        log(f"Email failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
