import os
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Literal

import requests
import numpy as np
import pandas as pd
from scipy.stats import poisson
from rapidfuzz import process, fuzz
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURACIÓN DESDE GITHUB SECRETS
# ==========================================
FOOTBALL_DATA_KEY = os.environ["FOOTBALL_DATA_KEY"]
ODDS_API_KEY = os.environ["ODDS_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
SHEETS_WEBHOOK_URL = os.environ["SHEETS_WEBHOOK_URL"]
SHEETS_SECRET = os.environ["SHEETS_SECRET"]

BANKROLL_MXN = float(os.environ.get("BANKROLL_MXN", "2000.0"))
FRACCION_KELLY = 0.25
PESO_PINNACLE = 0.75
EV_MINIMO = 0.03
TOP_PICKS_SEMANA = 10  # Subimos de 8 a 10 al analizar 7 competiciones europeas
UTC_OFFSET_LOCAL = -7  # Hora de Mazatlán / Sinaloa (MST = UTC-7)

LIGAS = [
    {"nombre": "Premier League",   "fd_code": "PL",  "odds_key": "soccer_epl"},
    {"nombre": "LaLiga",           "fd_code": "PD",  "odds_key": "soccer_spain_la_liga"},
    {"nombre": "Bundesliga",       "fd_code": "BL1", "odds_key": "soccer_germany_bundesliga"},
    {"nombre": "Serie A",          "fd_code": "SA",  "odds_key": "soccer_italy_serie_a"},
    {"nombre": "Ligue 1",          "fd_code": "FL1", "odds_key": "soccer_france_ligue_one"},
    {"nombre": "Primeira Liga",    "fd_code": "PPL", "odds_key": "soccer_portugal_primeira_liga"},
    {"nombre": "Champions League", "fd_code": "CL",  "odds_key": "soccer_uefa_champs_league"},
]

MODELOS_FREE = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
client = genai.Client(api_key=GEMINI_API_KEY)

# ==========================================
# 2. FASE 1: ESTADÍSTICAS + MOMIOS
# ==========================================
def obtener_estadisticas_equipos(fd_code: str) -> dict:
    url = f"https://api.football-data.org/v4/competitions/{fd_code}/matches?status=FINISHED"
    headers = {"X-Auth-Token": FOOTBALL_DATA_KEY}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    partidos = resp.json().get("matches", [])

    reg_l, reg_v = [], []
    for m in partidos:
        gl = m["score"]["fullTime"]["home"]
        gv = m["score"]["fullTime"]["away"]
        if gl is None or gv is None:
            continue
        reg_l.append({"equipo": m["homeTeam"]["name"], "fecha": m["utcDate"], "gf": gl, "gc": gv})
        reg_v.append({"equipo": m["awayTeam"]["name"], "fecha": m["utcDate"], "gf": gv, "gc": gl})

    df_l = pd.DataFrame(reg_l).sort_values("fecha")
    df_v = pd.DataFrame(reg_v).sort_values("fecha")
    media_l = df_l["gf"].mean()
    media_v = df_v["gf"].mean()

    stats = {}
    for eq in set(df_l["equipo"]).union(set(df_v["equipo"])):
        sl = df_l[df_l["equipo"] == eq]
        sv = df_v[df_v["equipo"] == eq]
        gf_casa = (0.6 * sl["gf"].mean() + 0.4 * sl.tail(5)["gf"].mean()) if len(sl) > 0 else media_l
        gc_casa = (0.6 * sl["gc"].mean() + 0.4 * sl.tail(5)["gc"].mean()) if len(sl) > 0 else media_v
        gf_fuera = (0.6 * sv["gf"].mean() + 0.4 * sv.tail(5)["gf"].mean()) if len(sv) > 0 else media_v
        gc_fuera = (0.6 * sv["gc"].mean() + 0.4 * sv.tail(5)["gc"].mean()) if len(sv) > 0 else media_l
        stats[eq] = {
            "gf_casa": round(gf_casa, 3),
            "gc_casa": round(gc_casa, 3),
            "gf_fuera": round(gf_fuera, 3),
            "gc_fuera": round(gc_fuera, 3),
            "media_liga_casa": round(media_l, 3),
            "media_liga_fuera": round(media_v, 3),
        }
    return stats

def obtener_momios_jornada(odds_key: str) -> list:
    url = f"https://api.the-odds-api.com/v4/sports/{odds_key}/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "eu",
        "markets": "h2h,totals",
        "oddsFormat": "decimal",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()

def emparejar_equipo(nombre_odds: str, lista_fd: list):
    match = process.extractOne(nombre_odds, lista_fd, scorer=fuzz.token_set_ratio)
    return match[0] if match and match[1] >= 65 else None

def ejecutar_fase1() -> pd.DataFrame:
    filas = []
    ahora = datetime.now(timezone.utc)
    limite = ahora + timedelta(days=7)

for liga in LIGAS:
        print(f"  -> Consultando {liga['nombre']}...")
        try:
            stats_eq = obtener_estadisticas_equipos(liga["fd_code"])
            if not stats_eq:
                print(f"     [Aviso] Aún sin historial suficiente en {liga['nombre']}, se omite.")
                continue
            nombres_fd = list(stats_eq.keys())
            eventos = obtener_momios_jornada(liga["odds_key"])
        except Exception as e:
            print(f"     [Aviso] {liga['nombre']} sin jornada activa o fuera de temporada ({e}). Continuando...")
            continue
        time.sleep(1)

        for ev in eventos:
            fecha_p = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            if not (ahora <= fecha_p <= limite):
                continue

            eq_l_odds = ev["home_team"]
            eq_v_odds = ev["away_team"]
            eq_l = emparejar_equipo(eq_l_odds, nombres_fd)
            eq_v = emparejar_equipo(eq_v_odds, nombres_fd)
            if not eq_l or not eq_v:
                continue

            m1, mx, m2, mo25, mu25 = [], [], [], [], []
            pin1 = pinx = pin2 = None

            for bm in ev.get("bookmakers", []):
                es_pin = (bm["key"] == "pinnacle")
                for mkt in bm.get("markets", []):
                    if mkt["key"] == "h2h":
                        precios = {o["name"]: o["price"] for o in mkt["outcomes"]}
                        if eq_l_odds in precios and eq_v_odds in precios and "Draw" in precios:
                            m1.append(precios[eq_l_odds])
                            mx.append(precios["Draw"])
                            m2.append(precios[eq_v_odds])
                            if es_pin:
                                pin1, pinx, pin2 = precios[eq_l_odds], precios["Draw"], precios[eq_v_odds]
                    elif mkt["key"] == "totals":
                        for o in mkt["outcomes"]:
                            if o.get("point") == 2.5:
                                if o["name"] == "Over":
                                    mo25.append(o["price"])
                                elif o["name"] == "Under":
                                    mu25.append(o["price"])

            if not m1 or pin1 is None:
                continue

            stl, stv = stats_eq[eq_l], stats_eq[eq_v]
            filas.append({
                "liga": liga["nombre"],
                "fecha_utc": fecha_p.strftime("%Y-%m-%d %H:%M"),
                "local": eq_l,
                "visitante": eq_v,
                "local_gf_casa": stl["gf_casa"],
                "local_gc_casa": stl["gc_casa"],
                "visita_gf_fuera": stv["gf_fuera"],
                "visita_gc_fuera": stv["gc_fuera"],
                "media_liga_casa": stl["media_liga_casa"],
                "media_liga_fuera": stl["media_liga_fuera"],
                "momio_local": round(sum(m1) / len(m1), 2),
                "momio_empate": round(sum(mx) / len(mx), 2),
                "momio_visita": round(sum(m2) / len(m2), 2),
                "pinnacle_local": pin1,
                "pinnacle_empate": pinx,
                "pinnacle_visita": pin2,
                "momio_over_25": round(sum(mo25) / len(mo25), 2) if mo25 else None,
                "momio_under_25": round(sum(mu25) / len(mu25), 2) if mu25 else None,
            })

    if not filas:
        return pd.DataFrame()
    return pd.DataFrame(filas).sort_values(["fecha_utc", "liga"])

# ==========================================
# 3. FASE 3: MOTOR MATEMÁTICO (+EV & KELLY)
# ==========================================
def dixon_coles_tau(x: int, y: int, lam_x: float, lam_y: float, rho: float = -0.08) -> float:
    if x == 0 and y == 0:
        return 1.0 - lam_x * lam_y * rho
    if x == 0 and y == 1:
        return 1.0 + lam_x * rho
    if x == 1 and y == 0:
        return 1.0 + lam_y * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0

def ejecutar_fase3(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    candidatos = []
    max_goles = 8

    for _, row in df.iterrows():
        gf_l = 0.65 * row["local_gf_casa"] + 0.35 * row["media_liga_casa"]
        gc_l = 0.65 * row["local_gc_casa"] + 0.35 * row["media_liga_fuera"]
        gf_v = 0.65 * row["visita_gf_fuera"] + 0.35 * row["media_liga_fuera"]
        gc_v = 0.65 * row["visita_gc_fuera"] + 0.35 * row["media_liga_casa"]

        lam_l = (gf_l / row["media_liga_casa"]) * (gc_v / row["media_liga_casa"]) * row["media_liga_casa"]
        lam_v = (gf_v / row["media_liga_fuera"]) * (gc_l / row["media_liga_fuera"]) * row["media_liga_fuera"]

        matriz = np.zeros((max_goles + 1, max_goles + 1))
        for i in range(max_goles + 1):
            for j in range(max_goles + 1):
                p = poisson.pmf(i, lam_l) * poisson.pmf(j, lam_v)
                tau = max(0.0, dixon_coles_tau(i, j, lam_l, lam_v))
                matriz[i, j] = p * tau
        matriz /= matriz.sum()

        p_pois_1 = np.tril(matriz, -1).sum()
        p_pois_x = np.trace(matriz)
        p_pois_2 = np.triu(matriz, 1).sum()
        p_pois_over = sum(matriz[i, j] for i in range(max_goles + 1) for j in range(max_goles + 1) if (i + j) > 2.5)
        p_pois_under = 1.0 - p_pois_over

        inv_pin = (1 / row["pinnacle_local"]) + (1 / row["pinnacle_empate"]) + (1 / row["pinnacle_visita"])
        pin_1 = (1 / row["pinnacle_local"]) / inv_pin
        pin_x = (1 / row["pinnacle_empate"]) / inv_pin
        pin_2 = (1 / row["pinnacle_visita"]) / inv_pin

        prob_1 = PESO_PINNACLE * pin_1 + (1 - PESO_PINNACLE) * p_pois_1
        prob_x = PESO_PINNACLE * pin_x + (1 - PESO_PINNACLE) * p_pois_x
        prob_2 = PESO_PINNACLE * pin_2 + (1 - PESO_PINNACLE) * p_pois_2

        mercados = [
            ("Local (1)", prob_1, row["momio_local"]),
            ("Empate (X)", prob_x, row["momio_empate"]),
            ("Visita (2)", prob_2, row["momio_visita"]),
        ]

        if pd.notna(row["momio_over_25"]) and pd.notna(row["momio_under_25"]):
            inv_tot = (1 / row["momio_over_25"]) + (1 / row["momio_under_25"])
            mkt_over = (1 / row["momio_over_25"]) / inv_tot
            mkt_under = (1 / row["momio_under_25"]) / inv_tot
            prob_over = PESO_PINNACLE * mkt_over + (1 - PESO_PINNACLE) * p_pois_over
            prob_under = PESO_PINNACLE * mkt_under + (1 - PESO_PINNACLE) * p_pois_under
            mercados.append(("Over 2.5 Goles", prob_over, row["momio_over_25"]))
            mercados.append(("Under 2.5 Goles", prob_under, row["momio_under_25"]))

        for nombre_mkt, prob_final, momio_ref in mercados:
            if pd.isna(momio_ref) or not (1.40 <= momio_ref <= 5.50):
                continue
            ev = (prob_final * momio_ref) - 1.0
            if ev >= EV_MINIMO:
                b = momio_ref - 1.0
                kelly_puro = ((b * prob_final) - (1.0 - prob_final)) / b
                stake_pct = min(kelly_puro * FRACCION_KELLY, 0.05)
                candidatos.append({
                    "liga": row["liga"],
                    "fecha_utc": row["fecha_utc"],
                    "local": row["local"],
                    "visitante": row["visitante"],
                    "partido": f"{row['local']} vs {row['visitante']}",
                    "mercado": nombre_mkt,
                    "goles_esperados": f"{lam_l:.2f} - {lam_v:.2f}",
                    "prob_modelo_%": round(prob_final * 100, 1),
                    "momio_referencia": momio_ref,
                    "momio_min_playdoit": round(1.02 / prob_final, 2),
                    "ev_%": round(ev * 100, 2),
                    "apuesta_sugerida_mxn": int(round(BANKROLL_MXN * stake_pct, 0)),
                })

    if not candidatos:
        return pd.DataFrame()

    return (
        pd.DataFrame(candidatos)
        .sort_values("ev_%", ascending=False)
        .drop_duplicates(subset=["partido"], keep="first")
        .head(TOP_PICKS_SEMANA)
        .reset_index(drop=True)
    )

# ==========================================
# 4. FASE 2: AGENTE AUDITOR CON IA + RSS
# ==========================================
class DictamenPartido(BaseModel):
    decision: Literal["APROBAR", "REDUCIR_STAKE", "DESCARTAR"]
    nivel_riesgo: Literal["BAJO", "MEDIO", "ALTO"]
    bajas_clave: str
    resumen_ejecutivo: str

def buscar_noticias_partido(local: str, visitante: str) -> str:
    limpiar = lambda s: s.replace("FC", "").replace("AFC", "").replace("CF", "").replace("RC ", "").replace("RCD ", "").strip()
    eq1, eq2 = limpiar(local), limpiar(visitante)
    consultas = [
        f'"{eq1}" "{eq2}" team news OR injuries OR lineup OR preview',
        f'"{eq1}" OR "{eq2}" injury OR lesionados OR bajas',
    ]
    titulares = []
    for q in consultas:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}+when:7d&hl=en-GB&gl=GB&ceid=GB:en"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                for item in root.findall(".//item")[:8]:
                    t = item.findtext("title", "")
                    if t and t not in titulares:
                        titulares.append(f"- {t}")
        except Exception:
            continue
    return "\n".join(titulares[:10]) if titulares else "Sin reportes recientes relevantes."

def ejecutar_fase2(df_cand: pd.DataFrame) -> pd.DataFrame:
    if df_cand.empty:
        return pd.DataFrame()

    resultados = []
    for _, row in df_cand.iterrows():
        noticias = buscar_noticias_partido(row["local"], row["visitante"])
        prompt = f"""
        Analiza el riesgo contextual para esta apuesta deportiva:
        - Partido: {row['partido']} ({row['liga']}) | Fecha UTC: {row['fecha_utc']}
        - Apuesta: {row['mercado']} | xG modelo: {row['goles_esperados']} | +EV: {row['ev_%']}%
        - Noticias recientes:
        {noticias}

        Reglas:
        - APROBAR si no hay bajas críticas que contradigan la apuesta.
        - REDUCIR_STAKE si hay bajas moderadas o dudas en el equipo apostado / defensas en Under 2.5.
        - DESCARTAR solo si hay bajas críticas graves que rompan la tesis.
        """
        dictamen = None
        for modelo in MODELOS_FREE:
            try:
                resp = client.models.generate_content(
                    model=modelo,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DictamenPartido,
                    ),
                )
                dictamen = json.loads(resp.text)
                break
            except Exception:
                time.sleep(2)

        if not dictamen:
            dictamen = {
                "decision": "REDUCIR_STAKE",
                "nivel_riesgo": "MEDIO",
                "bajas_clave": "Revisar alineación manualmente",
                "resumen_ejecutivo": "Respaldo preventivo por límite temporal de API.",
            }

        factor = {"APROBAR": 1.0, "REDUCIR_STAKE": 0.5, "DESCARTAR": 0.0}[dictamen["decision"]]
        fila = row.to_dict()
        fila["decision_ia"] = dictamen["decision"]
        fila["riesgo_ia"] = dictamen["nivel_riesgo"]
        fila["apuesta_final_mxn"] = int(round(row["apuesta_sugerida_mxn"] * factor, 0))
        fila["razon_ia"] = dictamen["resumen_ejecutivo"]
        resultados.append(fila)
        time.sleep(4)

    return pd.DataFrame(resultados)

# ==========================================
# 5. FASES 4 Y 5: TELEGRAM + WEBHOOK SHEETS
# ==========================================
def convertir_hora_local(fecha_utc_str: str) -> str:
    dt_local = datetime.strptime(fecha_utc_str, "%Y-%m-%d %H:%M") + timedelta(hours=UTC_OFFSET_LOCAL)
    return dt_local.strftime("%d/%m %I:%M %p")

def enviar_telegram(df_activos: pd.DataFrame):
    total = df_activos["apuesta_final_mxn"].sum()
    lineas = [
        "⚽ *REPORTE SEMANAL AUTOMÁTICO — AGENTE PLAYDOIT*",
        f"📋 Boletos: *{len(df_activos)}* | Inversión total: *${total} MXN*\n",
    ]
    for i, (_, r) in enumerate(df_activos.iterrows(), start=1):
        icono = "✅" if r["decision_ia"] == "APROBAR" else "🟡"
        lineas.append(
            f"{icono} *{i}. {r['partido']}* ({r['liga']})\n"
            f"🕒 `{convertir_hora_local(r['fecha_utc'])}` | 🎯 *{r['mercado']}*\n"
            f"📉 Mín. Playdoit: *{r['momio_min_playdoit']:.2f}* (+EV {r['ev_%']}%) | 💵 *${int(r['apuesta_final_mxn'])} MXN*\n"
            f"📝 _{r['razon_ia']}_\n"
        )
    msg = "\n".join(lineas)
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for parte in [msg[i:i+3900] for i in range(0, len(msg), 3900)]:
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": parte, "parse_mode": "Markdown"}, timeout=15).raise_for_status()

def registrar_sheets_webhook(df_activos: pd.DataFrame):
    boletos_payload = []
    for _, r in df_activos.iterrows():
        id_b = f"{r['fecha_utc'][:10]}_{r['local'][:4]}_{r['visitante'][:4]}_{r['mercado'][:5]}"
        boletos_payload.append({
            "id_boleto": id_b,
            "fecha_local": convertir_hora_local(r["fecha_utc"]),
            "liga": r["liga"],
            "partido": r["partido"],
            "mercado": r["mercado"],
            "prob_modelo": float(r["prob_modelo_%"]),
            "momio_min": float(r["momio_min_playdoit"]),
            "decision_ia": r["decision_ia"],
            "monto_mxn": int(r["apuesta_final_mxn"]),
        })

    resp = requests.post(
        SHEETS_WEBHOOK_URL,
        json={"secret": SHEETS_SECRET, "boletos": boletos_payload},
        timeout=30,
    )
    resp.raise_for_status()
    print(f"Respuesta Google Sheets Webhook: {resp.text}")

def main():
    df_f1 = ejecutar_fase1()
    df_f3 = ejecutar_fase3(df_f1)
    df_f2 = ejecutar_fase2(df_f3)

    if df_f2.empty:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": "⚽ Esta semana no hubo apuestas con +EV que cumplieran los filtros."},
            timeout=15,
        )
        return

    df_activos = df_f2[df_f2["decision_ia"] != "DESCARTAR"].sort_values("fecha_utc")
    if df_activos.empty:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": "⚽ Los candidatos matemáticos fueron descartados por el Agente IA por riesgo de bajas."},
            timeout=15,
        )
        return

    enviar_telegram(df_activos)
    registrar_sheets_webhook(df_activos)
    print(f"Flujo completado con {len(df_activos)} boletos.")

if __name__ == "__main__":
    main()
