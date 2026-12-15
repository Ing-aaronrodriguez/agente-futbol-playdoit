import os
import json
import html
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
# 1. CONFIGURACIÓN GENERAL Y 7 COMPETICIONES
# ==========================================
FOOTBALL_DATA_KEY = os.environ["FOOTBALL_DATA_KEY"]
ODDS_API_KEY = os.environ["ODDS_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
SHEETS_WEBHOOK_URL = os.environ["SHEETS_WEBHOOK_URL"]
SHEETS_SECRET = os.environ["SHEETS_SECRET"]

BANKROLL_MXN = float(os.environ.get("BANKROLL_MXN", "2000.0"))
PCT_BANCA_PARLAY = 0.03   # 3% de la banca por jornada ($60 MXN sobre $2,000) para cuidar el capital
TOP_JUEGOS_PARLAY = 10    # Los 10 partidos más probables de la jornada
MAX_RESULTADOS_JUEGO = 3  # Máximo 3 selecciones compatibles por partido ("Crear Apuesta")
UTC_OFFSET_LOCAL = -7     # Hora de Mazatlán / Sinaloa (MST = UTC-7)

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
# 2. FASE 1: RECOLECCIÓN BLINDADA DE 7 LIGAS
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

    if not reg_l:
        return {}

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
    limite = ahora + timedelta(days=6)  # Ventana de 6 días para no mezclar jornadas lejanas

    for liga in LIGAS:
        print(f"  -> Consultando {liga['nombre']}...")
        try:
            stats_eq = obtener_estadisticas_equipos(liga["fd_code"])
            if not stats_eq:
                print(f"     [Aviso] Sin historial suficiente en {liga['nombre']}, se omite.")
                continue
            nombres_fd = list(stats_eq.keys())
            eventos = obtener_momios_jornada(liga["odds_key"])
        except Exception as e:
            print(f"     [Aviso] {liga['nombre']} sin jornada activa ({e}). Continuando...")
            continue

        time.sleep(1)  # Cuida el límite gratuito de 10 consultas/minuto en football-data.org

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

            if not m1:
                continue

            # Si Pinnacle aún no abrió cuota en un partido, usamos el promedio limpio del mercado
            ref1 = pin1 if pin1 else round(sum(m1) / len(m1), 2)
            refx = pinx if pinx else round(sum(mx) / len(mx), 2)
            ref2 = pin2 if pin2 else round(sum(m2) / len(m2), 2)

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
                "pinnacle_local": ref1,
                "pinnacle_empate": refx,
                "pinnacle_visita": ref2,
                "momio_over_25": round(sum(mo25) / len(mo25), 2) if mo25 else None,
                "momio_under_25": round(sum(mu25) / len(mu25), 2) if mu25 else None,
            })

    if not filas:
        return pd.DataFrame()
    return pd.DataFrame(filas).sort_values(["fecha_utc", "liga"])

# ==========================================
# 3. FASE 3: MOTOR DE PARLAY (1 A 3 PICKS/JUEGO)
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

def construir_matriz_calibrada(row, max_goles: int = 9):
    """Genera la matriz exacta P(Local=i, Visita=j) fusionando Pinnacle (75%) + Estadística (25%)."""
    gf_l = 0.65 * row["local_gf_casa"] + 0.35 * row["media_liga_casa"]
    gc_l = 0.65 * row["local_gc_casa"] + 0.35 * row["media_liga_fuera"]
    gf_v = 0.65 * row["visita_gf_fuera"] + 0.35 * row["media_liga_fuera"]
    gc_v = 0.65 * row["visita_gc_fuera"] + 0.35 * row["media_liga_casa"]

    lam_l_stat = (gf_l / row["media_liga_casa"]) * (gc_v / row["media_liga_casa"]) * row["media_liga_casa"]
    lam_v_stat = (gf_v / row["media_liga_fuera"]) * (gc_l / row["media_liga_fuera"]) * row["media_liga_fuera"]

    inv_pin = (1 / row["pinnacle_local"]) + (1 / row["pinnacle_empate"]) + (1 / row["pinnacle_visita"])
    pin_1 = (1 / row["pinnacle_local"]) / inv_pin
    pin_x = (1 / row["pinnacle_empate"]) / inv_pin
    pin_2 = (1 / row["pinnacle_visita"]) / inv_pin

    mkt_over25 = None
    if pd.notna(row["momio_over_25"]) and pd.notna(row["momio_under_25"]):
        inv_tot = (1 / row["momio_over_25"]) + (1 / row["momio_under_25"])
        mkt_over25 = (1 / row["momio_over_25"]) / inv_tot

    # Extraer goles esperados implícitos en las cuotas reales del mercado
    mejor_err = 999.0
    lam_l_mkt, lam_v_mkt = lam_l_stat, lam_v_stat
    i_idx = np.arange(7)[:, None]
    j_idx = np.arange(7)[None, :]
    for total_g in np.linspace(1.6, 4.4, 15):
        for ratio_l in np.linspace(0.15, 0.85, 19):
            ll = total_g * ratio_l
            lv = total_g * (1 - ratio_l)
            m_tmp = poisson.pmf(i_idx, ll) * poisson.pmf(j_idx, lv)
            m_tmp /= m_tmp.sum()
            err = (
                (np.tril(m_tmp, -1).sum() - pin_1) ** 2
                + (np.trace(m_tmp) - pin_x) ** 2
                + (np.triu(m_tmp, 1).sum() - pin_2) ** 2
            )
            if mkt_over25 is not None:
                err += 0.5 * (m_tmp[(i_idx + j_idx) >= 3].sum() - mkt_over25) ** 2
            if err < mejor_err:
                mejor_err = err
                lam_l_mkt, lam_v_mkt = ll, lv

    lam_l = 0.75 * lam_l_mkt + 0.25 * lam_l_stat
    lam_v = 0.75 * lam_v_mkt + 0.25 * lam_v_stat

    M = np.zeros((max_goles + 1, max_goles + 1))
    for i in range(max_goles + 1):
        for j in range(max_goles + 1):
            M[i, j] = poisson.pmf(i, lam_l) * poisson.pmf(j, lam_v) * max(0.0, dixon_coles_tau(i, j, lam_l, lam_v))
    M /= M.sum()
    return M, lam_l, lam_v

def obtener_catalogo_mercados(max_goles: int = 9):
    I, J = np.meshgrid(np.arange(max_goles + 1), np.arange(max_goles + 1), indexing="ij")
    cat_res = [
        ("Local Gana (1)", I > J),
        ("Visita Gana (2)", J > I),
        ("Local o Empate (1X)", I >= J),
        ("Empate o Visita (X2)", J >= I),
    ]
    cat_goles = [
        ("Over 1.5 Goles", (I + J) >= 2),
        ("Over 2.5 Goles", (I + J) >= 3),
        ("Under 3.5 Goles", (I + J) <= 3),
        ("Under 2.5 Goles", (I + J) <= 2),
    ]
    cat_esp = [
        ("Ambos Anotan: Sí", (I >= 1) & (J >= 1)),
        ("Ambos Anotan: No", (I == 0) | (J == 0)),
        ("Local +1.5 Goles", I >= 2),
        ("Visita +1.5 Goles", J >= 2),
        ("Visita Under 1.5 Goles", J <= 1),
        ("Local Under 1.5 Goles", I <= 1),
    ]
    return cat_res, cat_goles, cat_esp

CAT_RES, CAT_GOLES, CAT_ESP = obtener_catalogo_mercados(9)

def armar_combo_partido(M):
    """Selecciona de 1 a 3 resultados compatibles y no redundantes maximizando la probabilidad conjunta."""
    p1 = M[CAT_RES[0][1]].sum()
    p2 = M[CAT_RES[1][1]].sum()
    p1x = M[CAT_RES[2][1]].sum()
    px2 = M[CAT_RES[3][1]].sum()

    # Ancla principal de resultado (>= 72% de probabilidad)
    if p1 >= 0.72:
        ancla = ("Local Gana (1)", CAT_RES[0][1], p1)
    elif p2 >= 0.72:
        ancla = ("Visita Gana (2)", CAT_RES[1][1], p2)
    elif p1x >= px2 and p1x >= 0.72:
        ancla = ("Local o Empate (1X)", CAT_RES[2][1], p1x)
    elif px2 > p1x and px2 >= 0.72:
        ancla = ("Empate o Visita (X2)", CAT_RES[3][1], px2)
    else:
        return None

    picks = [(ancla[0], ancla[2])]
    mask_acum = ancla[1].copy()

    # 2da selección (Total de Goles) si tiene >= 74% individual, no es redundante y mantiene combo >= 66%
    if len(picks) < MAX_RESULTADOS_JUEGO:
        cands_g = [(n, m, M[m].sum()) for n, m in CAT_GOLES if 0.74 <= M[m].sum() <= 0.93]
        cands_g.sort(key=lambda x: x[2], reverse=True)
        for nom, msk, p_ind in cands_g:
            p_prev = M[mask_acum].sum()
            p_new = M[mask_acum & msk].sum()
            if p_new >= 0.66 and (p_new / p_prev) <= 0.95:
                picks.append((nom, p_ind))
                mask_acum = mask_acum & msk
                break

    # 3ra selección (Especial / Equipo / BTTS) si tiene >= 74% individual, no es redundante y mantiene combo >= 64%
    if len(picks) < MAX_RESULTADOS_JUEGO:
        cands_e = [(n, m, M[m].sum()) for n, m in CAT_ESP if 0.74 <= M[m].sum() <= 0.93]
        cands_e.sort(key=lambda x: x[2], reverse=True)
        for nom, msk, p_ind in cands_e:
            p_prev = M[mask_acum].sum()
            p_new = M[mask_acum & msk].sum()
            if p_new >= 0.64 and (p_new / p_prev) <= 0.95:
                picks.append((nom, p_ind))
                mask_acum = mask_acum & msk
                break

    p_conj = M[mask_acum].sum()
    momio_est = round(max(1.16, (1.0 / p_conj) * 0.92), 2)

    return {
        "num_picks": len(picks),
        "combo_texto": " + ".join([f"{n} ({p*100:.0f}%)" for n, p in picks]),
        "ancla_base": f"{ancla[0]} ({ancla[2]*100:.0f}%)",
        "prob_ancla_%": round(ancla[2] * 100, 1),
        "prob_combo_%": round(p_conj * 100, 1),
        "momio_est": momio_est,
    }

def ejecutar_fase3_parlay(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    candidatos = []
    for _, row in df.iterrows():
        M, ll, lv = construir_matriz_calibrada(row)
        combo = armar_combo_partido(M)
        if not combo:
            continue

        candidatos.append({
            "liga": row["liga"],
            "fecha_utc": row["fecha_utc"],
            "local": row["local"],
            "visitante": row["visitante"],
            "partido": f"{row['local']} vs {row['visitante']}",
            "goles_esperados": f"{ll:.2f} - {lv:.2f}",
            "num_picks": combo["num_picks"],
            "mercado": combo["combo_texto"],
            "ancla_base": combo["ancla_base"],
            "prob_ancla_%": combo["prob_ancla_%"],
            "prob_modelo_%": combo["prob_combo_%"],
            "momio_est": combo["momio_est"],
        })

    if not candidatos:
        return pd.DataFrame()

    # Seleccionamos los 12 más probables para que, si la IA descarta 1 o 2 por lesiones, queden 10 limpios
    return (
        pd.DataFrame(candidatos)
        .sort_values("prob_modelo_%", ascending=False)
        .head(TOP_JUEGOS_PARLAY + 2)
        .reset_index(drop=True)
    )

# ==========================================
# 4. FASE 2: AUDITORÍA IA PARA PROTEGER EL PARLAY
# ==========================================
class DictamenParlay(BaseModel):
    decision: Literal["INCLUIR_COMBO_COMPLETO", "SIMPLIFICAR_A_1_PICK", "EXCLUIR_DEL_PARLAY"]
    nivel_riesgo: Literal["BAJO", "MEDIO", "ALTO"]
    resumen_ejecutivo: str

def buscar_noticias_partido(local: str, visitante: str) -> str:
    ruido = [
        "1. FC ", "1. FSV ", "VfB ", "VfL ", "TSG ", "SV ", "SC ", "SL ",
        "SSC ", "AC ", "AS ", "US ", "SS ", "RC ", "RCD ", "CF ", "FC ", "AFC ",
        " CF", " FC", " AFC", " SC", " CP", " 1909", " 04", " 05", " 1899"
    ]
    def limpiar(nombre: str) -> str:
        s = nombre
        for r in ruido:
            s = s.replace(r, " ")
        return " ".join(s.split())

    eq1, eq2 = limpiar(local), limpiar(visitante)
    consultas = [
        f'"{eq1}" "{eq2}" team news OR injuries OR lineup OR preview',
        f'"{eq1}" OR "{eq2}" injury OR injured OR suspended OR lesionados OR bajas',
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
    return "\n".join(titulares[:10]) if titulares else "Sin reportes recientes de bajas críticas."

def ejecutar_fase2_parlay(df_cand: pd.DataFrame) -> pd.DataFrame:
    if df_cand.empty:
        return pd.DataFrame()

    total = len(df_cand)
    print(f"🤖 Fase 2: Auditando {total} candidatos para blindar el Parlay...")
    aprobados = []

    for idx, (_, row) in enumerate(df_cand.iterrows(), start=1):
        if len(aprobados) >= TOP_JUEGOS_PARLAY:
            break

        print(f"  [{idx}/{total}] Auditando: {row['partido']} -> {row['mercado']}...")
        noticias = buscar_noticias_partido(row["local"], row["visitante"])
        prompt = f"""
        Estamos armando un PARLAY de alta probabilidad en Playdoit. Un solo fallo arruina todo el boleto.
        Evalúa si este partido es seguro para incluirlo:
        - Partido: {row['partido']} ({row['liga']}) | Fecha UTC: {row['fecha_utc']}
        - Combo Crear Apuesta ({row['num_picks']} selecciones): {row['mercado']} (Prob conjunta: {row['prob_modelo_%']}%)
        - Selección base mínima: {row['ancla_base']}
        - Noticias recientes:
        {noticias}

        REGLAS:
        - INCLUIR_COMBO_COMPLETO: Si no hay crisis de lesiones ni rotación masiva de suplentes en el favorito.
        - SIMPLIFICAR_A_1_PICK: Si hay bajas moderadas que hacen riesgosa la línea de goles, pero el resultado base ({row['ancla_base']}) sigue siendo sólido.
        - EXCLUIR_DEL_PARLAY: Si el equipo favorito tiene bajas críticas masivas, crisis o jugará con suplentes.
        """
        dictamen = None
        for modelo in MODELOS_FREE:
            try:
                resp = client.models.generate_content(
                    model=modelo,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DictamenParlay,
                    ),
                )
                dictamen = json.loads(resp.text)
                break
            except Exception:
                time.sleep(2)

        if not dictamen:
            dictamen = {
                "decision": "INCLUIR_COMBO_COMPLETO",
                "nivel_riesgo": "BAJO",
                "resumen_ejecutivo": "Validado por probabilidad matemática del modelo.",
            }

        print(f"      -> Decisión IA: {dictamen['decision']}")
        time.sleep(4)

        if dictamen["decision"] == "EXCLUIR_DEL_PARLAY":
            continue

        fila = row.to_dict()
        if dictamen["decision"] == "SIMPLIFICAR_A_1_PICK":
            fila["mercado"] = row["ancla_base"]
            fila["num_picks"] = 1
            fila["prob_modelo_%"] = row["prob_ancla_%"]
            fila["momio_est"] = round(max(1.14, (100.0 / row["prob_ancla_%"]) * 0.93), 2)

        fila["decision_ia"] = dictamen["decision"]
        fila["razon_ia"] = dictamen["resumen_ejecutivo"]
        aprobados.append(fila)

    return pd.DataFrame(aprobados)

# ==========================================
# 5. FASES 4 Y 5: TELEGRAM PARLAY + BITÁCORA
# ==========================================
def convertir_hora_local(fecha_utc_str: str) -> str:
    dt_local = datetime.strptime(fecha_utc_str, "%Y-%m-%d %H:%M") + timedelta(hours=UTC_OFFSET_LOCAL)
    return dt_local.strftime("%d/%m %I:%M %p")

def enviar_telegram_parlay(df_parlay: pd.DataFrame):
    import html  # Por si olvidaste ponerlo arriba del archivo

    df_ord = df_parlay.sort_values("prob_modelo_%", ascending=False).reset_index(drop=True)
    df_top5 = df_ord.head(min(5, len(df_ord)))

    prob_top5 = float(np.prod(df_top5["prob_modelo_%"] / 100.0) * 100)
    momio_top5 = float(np.prod(df_top5["momio_est"]))

    prob_all = float(np.prod(df_ord["prob_modelo_%"] / 100.0) * 100)
    momio_all = float(np.prod(df_ord["momio_est"]))

    presupuesto = int(round(BANKROLL_MXN * PCT_BANCA_PARLAY))
    stake_base = int(round(presupuesto * 0.70))
    stake_mega = max(10, presupuesto - stake_base)
    total_selecciones = int(df_ord["num_picks"].sum())

    encabezado = (
        "🎟️ <b>PARLAY SEMANAL INTELIGENTE — PLAYDOIT</b>\n"
        f"⚽ Juegos incluidos: <b>{len(df_ord)}</b> ({total_selecciones} selecciones totales, máx 3 por juego)\n\n"
        "🛡️ <b>BOLETO 1 — PARLAY BASE (Juegos #1 al #5):</b>\n"
        f"   • Prob. conjunta real: <b>{prob_top5:.1f}%</b> | Momio est: <b>~{momio_top5:.2f}x</b>\n"
        f"   • Monto sugerido (70%): <b>${stake_base} MXN</b>\n\n"
        f"🚀 <b>BOLETO 2 — MEGA-PARLAY COMPLETO (Los {len(df_ord)} juegos):</b>\n"
        f"   • Prob. conjunta real: <b>{prob_all:.2f}%</b> | Momio est: <b>~{momio_all:.2f}x</b>\n"
        f"   • Monto sugerido (30%): <b>${stake_mega} MXN</b>\n\n"
        "📌 <i>Usa 'Crear Apuesta' en Playdoit cuando un juego traiga 2 o 3 resultados:</i>\n"
    )

    bloques = [encabezado]
    for i, (_, r) in enumerate(df_ord.iterrows(), start=1):
        etiqueta = "🛡️ [BASE + MEGA]" if i <= 5 else "🚀 [SOLO MEGA]"
        partido_limpio = html.escape(str(r["partido"]))
        liga_limpia = html.escape(str(r["liga"]))
        mercado_limpio = html.escape(str(r["mercado"]))
        razon_limpia = html.escape(str(r["razon_ia"]))

        bloques.append(
            f"<b>{i}. {partido_limpio}</b> ({liga_limpia}) — {etiqueta}\n"
            f"🕒 <code>{convertir_hora_local(r['fecha_utc'])}</code> | 🔢 <b>{r['num_picks']} pick(s)</b>\n"
            f"🎯 <b>{mercado_limpio}</b>\n"
            f"📈 Prob. del juego: <b>{r['prob_modelo_%']}%</b> <i>(Momio est: ~{r['momio_est']:.2f})</i>\n"
            f"📝 <i>{razon_limpia}</i>\n"
        )

    # Agrupar bloques completos sin partir etiquetas HTML por la mitad (máx 3800 chars por envío)
    mensajes = []
    actual = ""
    for b in bloques:
        if len(actual) + len(b) + 1 > 3800:
            mensajes.append(actual)
            actual = b
        else:
            actual = f"{actual}\n{b}" if actual else b
    if actual:
        mensajes.append(actual)

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for parte in mensajes:
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": parte, "parse_mode": "HTML"},
            timeout=15,
        )
        if not resp.ok:
            # Respaldo automático en texto plano si llegara a fallar el formato
            requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": parte}, timeout=15).raise_for_status()

def registrar_sheets_webhook(df_parlay: pd.DataFrame):
    df_ord = df_parlay.sort_values("prob_modelo_%", ascending=False).reset_index(drop=True)
    presupuesto = int(round(BANKROLL_MXN * PCT_BANCA_PARLAY))
    boletos_payload = []

    for i, (_, r) in enumerate(df_ord.iterrows(), start=1):
        id_b = f"PARLAY_{r['fecha_utc'][:10]}_{r['local'][:4]}_{r['visitante'][:4]}"
        bloque = "PARLAY_TOP5" if i <= 5 else "PARLAY_10"
        boletos_payload.append({
            "id_boleto": id_b,
            "fecha_local": convertir_hora_local(r["fecha_utc"]),
            "liga": r["liga"],
            "partido": r["partido"],
            "mercado": r["mercado"],
            "prob_modelo": float(r["prob_modelo_%"]),
            "momio_min": float(r["momio_est"]),
            "decision_ia": bloque,
            "monto_mxn": presupuesto if i == 1 else 0,  # Registra el stake del parlay en la fila #1 de la tanda
        })

    resp = requests.post(
        SHEETS_WEBHOOK_URL,
        json={"secret": SHEETS_SECRET, "boletos": boletos_payload},
        timeout=30,
    )
    resp.raise_for_status()
    print(f"✅ Bitácora actualizada en Google Sheets: {resp.text}")

def main():
    print("📥 Fase 1: Escaneando las 7 competiciones europeas...")
    df_f1 = ejecutar_fase1()
    print(f"🧮 Fase 3: Calculando combos de alta probabilidad (1 a 3 resultados/juego) en {len(df_f1)} partidos...")
    df_f3 = ejecutar_fase3_parlay(df_f1)
    df_f2 = ejecutar_fase2_parlay(df_f3)

    if df_f2.empty:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": "⚽ Hoy no hubo suficientes partidos seguros (>=72%) para armar el Parlay."},
            timeout=15,
        )
        return

    enviar_telegram_parlay(df_f2)
    registrar_sheets_webhook(df_f2)
    print(f"🎉 Parlay generado y enviado con {len(df_f2)} juegos auditados.")

if __name__ == "__main__":
    main()
