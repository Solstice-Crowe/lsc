"""Genera informe_LSC.pdf (un solo PDF) con las 6 secciones pedidas y las 4 figuras obligatorias.

Todo lo que depende de datos (conteos, balanceo, muestras, partición, matriz de confusión, métricas)
se calcula a partir de data/metadata.csv, data/secuencias/ y modelo/ . Si todavía no existen, la sección
queda marcada como PENDIENTE: el informe nunca inventa resultados.

Uso:  python generar_informe.py
"""
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
                                KeepTogether, HRFlowable)
from config import *

# ───────────────────────── Paleta y fuentes ─────────────────────────
NAVY, TEAL, GOLD, CORAL, INK, MUTED, LIGHT = "#12355B", "#1B998B", "#F2B134", "#E4572E", "#22303C", "#6B7A8C", "#EEF4F6"
FIG_DIR = BASE_DIR / "informe_figuras"
_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for nom, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
               ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")]:
    pdfmetrics.registerFont(TTFont(nom, str(_ttf / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})

CONEXIONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ───────────────────────── Carga de datos ─────────────────────────
def cargar_estado():
    df = pd.read_csv(META_CSV) if META_CSV.exists() else pd.DataFrame(columns=META_COLS)
    if "fuente" not in df.columns:
        df["fuente"] = "(sin dato)"
    res = cm = None
    if (MODEL_DIR / "resultados.json").exists():
        res = json.loads((MODEL_DIR / "resultados.json").read_text(encoding="utf-8"))
    if (MODEL_DIR / "matriz_confusion.csv").exists():
        cm = pd.read_csv(MODEL_DIR / "matriz_confusion.csv", index_col=0, encoding="utf-8-sig")
    return df, res, cm


def tipo_clase(c):
    return "reposo" if c == REPOSO else ("dinámica" if c in DINAMICAS else "estática")


# ───────────────────────── Figuras ─────────────────────────
def guardar(fig, nombre):
    FIG_DIR.mkdir(exist_ok=True)
    p = FIG_DIR / nombre
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def fig_pendiente(nombre, titulo, msg, size=(8.5, 3.2)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.9, boxstyle="round,pad=0.01,rounding_size=0.03",
                                fc=LIGHT, ec=MUTED, ls="--", lw=1.2))
    ax.text(0.5, 0.62, "PENDIENTE", ha="center", fontsize=15, color=GOLD, weight="bold")
    ax.text(0.5, 0.45, titulo, ha="center", fontsize=10.5, color=NAVY, weight="bold")
    ax.text(0.5, 0.27, msg, ha="center", va="center", fontsize=8.5, color=MUTED, linespacing=1.5)
    return guardar(fig, nombre)


def fig_balance(conteo):
    if conteo[LETRAS].sum() == 0:
        return fig_pendiente("fig_balance.png", "Gráfico de barras del balanceo de clases",
                             "Se genera automáticamente cuando data/metadata.csv tenga ejemplos.\n"
                             "Ejecute: python importar_lsc70.py --ruta <LSC70AN>  y/o  python capturar_datos.py ...")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    cols = [GOLD if tipo_clase(c) == "dinámica" else (MUTED if c == REPOSO else TEAL) for c in CLASES]
    ax.bar(range(len(CLASES)), conteo[CLASES].values, color=cols, width=0.78)
    media = conteo[LETRAS].mean()
    ax.axhline(media, color=NAVY, ls="--", lw=1)
    ax.text(len(CLASES) - 0.5, media, f"media letras = {media:.0f}  ", color=NAVY, fontsize=8, va="top", ha="right", bbox=dict(fc="white", ec="none", pad=1))
    for i, v in enumerate(conteo[CLASES].values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(CLASES))); ax.set_xticklabels(CLASES, fontsize=8)
    ax.get_xticklabels()[-1].set_fontsize(5.5)
    ax.set_ylabel("Secuencias"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(color=TEAL, label="Estática"), Patch(color=GOLD, label="Dinámica (LSC70)"),
                       Patch(color=MUTED, label="Reposo")], frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_ylim(0, conteo[CLASES].max() * 1.15)
    return guardar(fig, "fig_balance.png")


def dibujar_mano(ax, frames, color_ini=TEAL, color_fin=NAVY):
    alphas, cols = [0.3, 0.6, 1.0], [color_ini, color_ini, color_fin]
    for f, al, c in zip(frames, alphas, cols):
        pts = f[:63].reshape(21, 3)
        for a, b in CONEXIONES:
            ax.plot([pts[a, 0], pts[b, 0]], [-pts[a, 1], -pts[b, 1]], color=c, alpha=al, lw=1.1)
        ax.scatter(pts[:, 0], -pts[:, 1], s=5, color=c, alpha=al, zorder=3)
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.axis("off")


def fig_muestras(df):
    if df.empty:
        return fig_pendiente("fig_muestras.png", "Muestras visuales del dataset procesado",
                             "Se dibujan los 21 puntos de la mano (primer, intermedio y último fotograma)\n"
                             "de secuencias reales de data/secuencias/ cuando existan.")
    orden = [c for c in DINAMICAS + LETRAS + [REPOSO] if c in set(df["letra"])]
    sel = list(dict.fromkeys(orden))[:12]
    if not sel:
        return fig_muestras(df.iloc[0:0])
    cols = 6; filas = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(9, 1.75 * filas + 0.3), squeeze=False)
    for ax in axs.flat: ax.axis("off")
    for ax, c in zip(axs.flat, sel):
        fila = df[df["letra"] == c].iloc[0]
        seq = np.load(SEQ_DIR / fila["archivo"])
        slot = 0 if np.abs(seq[:, :63]).sum() > 0 else 1
        s = seq[:, slot * 65:(slot + 1) * 65]
        dibujar_mano(ax, [s[0], s[len(s) // 2], s[-1]])
        ax.set_title(f"{c} · {tipo_clase(c)}", fontsize=8.5, color=NAVY, pad=2)
    fig.tight_layout()
    return guardar(fig, "fig_muestras.png")


def filas_arquitectura():
    filas, dim, params_tot = [("Entrada", f"({SEQ_LEN}, {N_FEATURES})", 0, "in")], N_FEATURES, 0
    ultima = max(i for i, c in enumerate(CAPAS) if c[0] == "LSTM")
    for i, (t, v) in enumerate(CAPAS):
        if t == "LSTM":
            p = 4 * (v * (dim + v) + v); dim = v
            filas.append((f"LSTM · {v} unidades", f"({SEQ_LEN}, {v})" if i != ultima else f"({v},)", p, "lstm"))
        elif t == "Dense":
            p = dim * v + v; dim = v
            filas.append((f"Dense · {v} · ReLU", f"({v},)", p, "dense"))
        else:
            p = 0; filas.append((f"Dropout · {v}", f"({dim},)", 0, "drop"))
    p = dim * len(CLASES) + len(CLASES)
    filas.append((f"Dense · {len(CLASES)} · Softmax", f"({len(CLASES)},)", p, "out"))
    return filas


def fig_arquitectura():
    filas = filas_arquitectura()
    colmap = {"in": MUTED, "lstm": TEAL, "dense": NAVY, "drop": GOLD, "out": CORAL}
    fig, ax = plt.subplots(figsize=(7.2, 6.4)); ax.axis("off")
    h, gap = 0.62, 0.34
    y_last = -(len(filas) - 1) * (h + gap) - h
    ax.set_xlim(0, 10); ax.set_ylim(y_last - 0.95, 0.3)
    for i, (nom, forma, par, k) in enumerate(filas):
        y = -i * (h + gap) - h
        ax.add_patch(FancyBboxPatch((0.4, y), 4.6, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=colmap[k], ec="none"))
        ax.text(2.7, y + h / 2, nom, ha="center", va="center", color="white", fontsize=10, weight="bold")
        ax.text(5.35, y + h / 2, f"salida {forma}", va="center", fontsize=8.8, color=INK)
        if par:
            ax.text(9.9, y + h / 2, f"{par:,} par.".replace(",", "."), va="center", ha="right", fontsize=8.8, color=MUTED)
        if i < len(filas) - 1:
            ax.annotate("", xy=(2.7, y - gap + 0.02), xytext=(2.7, y), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    total = sum(f[2] for f in filas)
    ax.text(0.4, y_last - 0.6, f"Total de parámetros entrenables: {total:,}".replace(",", "."),
            fontsize=9.5, color=NAVY, weight="bold")
    return guardar(fig, "fig_arquitectura.png"), total


def fig_pipeline():
    pasos = ["Fotograma\n(JPG LSC70 o\ncámara)", "MediaPipe\npalma + 21\npuntos", "Normalización\nmuñeca · escala ·\nmano derecha",
             "Secuencia\n30 × 130", "3 × LSTM\n(tiempo)", "Dense +\nSoftmax", f"Letra\n({len(CLASES)} clases)"]
    cols = [MUTED, TEAL, TEAL, NAVY, NAVY, NAVY, CORAL]
    fig, ax = plt.subplots(figsize=(9, 1.9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 1.6)
    w, g = 1.22, 0.24
    for i, (t, c) in enumerate(zip(pasos, cols)):
        x = 0.1 + i * (w + g)
        ax.add_patch(FancyBboxPatch((x, 0.3), w, 1.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc=c, ec="none"))
        ax.text(x + w / 2, 0.8, t, ha="center", va="center", color="white", fontsize=7.4, weight="bold", linespacing=1.3)
        if i < len(pasos) - 1:
            ax.annotate("", xy=(x + w + g - 0.02, 0.8), xytext=(x + w + 0.02, 0.8),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    return guardar(fig, "fig_pipeline.png")


def fig_curvas(res):
    if not res:
        return fig_pendiente("fig_curvas.png", "Curvas de aprendizaje", "Se generan al ejecutar python entrenar.py", (8.5, 2.4))
    h = res["historial"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    for ax, (k, t) in zip(axs, [("loss", "Pérdida (entropía cruzada)"), ("accuracy", "Exactitud")]):
        ax.plot(h[k], color=TEAL, label="entrenamiento"); ax.plot(h["val_" + k], color=CORAL, label="validación")
        ax.axvline(res["mejor_epoca"] - 1, color=MUTED, ls=":", lw=1)
        ax.set_title(t, fontsize=10, color=NAVY); ax.set_xlabel("época"); ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return guardar(fig, "fig_curvas.png")


def fig_confusion(cm):
    if cm is None:
        return fig_pendiente("fig_confusion.png", "Matriz de confusión final (conjunto de prueba)",
                             "Se genera al ejecutar python entrenar.py (usa modelo/matriz_confusion.csv).", (7, 3.6))
    v = cm.values.astype(float)
    norm = v / np.maximum(v.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#FFFFFF", TEAL, NAVY]), vmin=0, vmax=1)
    n = len(cm)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(cm.columns, fontsize=7); ax.set_yticklabels(cm.index, fontsize=7)
    ax.set_xlabel("Letra predicha"); ax.set_ylabel("Letra real")
    if n <= 30:
        for i in range(n):
            for j in range(n):
                if v[i, j] > 0:
                    ax.text(j, i, int(v[i, j]), ha="center", va="center", fontsize=5.5,
                            color="white" if norm[i, j] > 0.5 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Proporción por fila (recall)", fontsize=8)
    return guardar(fig, "fig_confusion.png")


# ───────────────────────── Estilos y componentes PDF ─────────────────────────
def est(nombre, **kw):
    base = dict(fontName="DV", fontSize=9.3, leading=14, textColor=colors.HexColor(INK), alignment=TA_LEFT)
    base.update(kw)
    return ParagraphStyle(nombre, **base)


S = {
    "p": est("p", spaceAfter=6), "peq": est("peq", fontSize=8, leading=11, textColor=colors.HexColor(MUTED)),
    "h1": est("h1", fontName="DV-B", fontSize=16, leading=20, textColor=colors.HexColor(NAVY), spaceBefore=6, spaceAfter=2, keepWithNext=1),
    "h2": est("h2", fontName="DV-B", fontSize=11, leading=15, textColor=colors.HexColor(TEAL), spaceBefore=8, spaceAfter=3, keepWithNext=1),
    "cel": est("cel", fontSize=8, leading=10.5), "celb": est("celb", fontName="DV-B", fontSize=8, leading=10.5, textColor=colors.white),
    "cap": est("cap", fontName="DV-I", fontSize=8, leading=11, textColor=colors.HexColor(MUTED), spaceAfter=10),
    "li": est("li", leftIndent=12, bulletIndent=2, spaceAfter=2),
}


def P(t, s="p"): return Paragraph(t, S[s])


def titulo(num, txt):
    hr = HRFlowable(width="100%", thickness=1.6, color=colors.HexColor(TEAL), spaceAfter=8)
    hr.keepWithNext = True
    return [Spacer(1, 4), Paragraph(f'<font color="{TEAL}">{num}</font>&nbsp;&nbsp;{txt}', S["h1"]), hr]


def vinietas(items): return [Paragraph(i, S["li"], bulletText="•") for i in items]


def caja(txt, color=GOLD, titulo_=None):
    cont = [Paragraph((f"<b>{titulo_}</b><br/>" if titulo_ else "") + txt, est("c", fontSize=8.8, leading=13))]
    t = Table([[cont]], colWidths=[17 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT)),
                           ("LINEBEFORE", (0, 0), (0, -1), 3.5, colors.HexColor(color)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return [t, Spacer(1, 8)]


def tabla(datos, anchos, encabezado=True, alinear_der=()):
    filas = []
    for i, f in enumerate(datos):
        filas.append([Paragraph(str(c), S["celb"] if (encabezado and i == 0) else S["cel"]) for c in f])
    t = Table(filas, colWidths=[a * cm for a in anchos], repeatRows=1 if encabezado else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
          ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DEE5"))]
    if encabezado:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL))]
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor(LIGHT)) for i in range(2, len(filas), 2)]
    t.setStyle(TableStyle(st))
    return t


def figura(path, ancho_cm, pie, antes=None):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return KeepTogether(([Paragraph(antes, S["h2"])] if antes else []) +
                        [Image(str(path), width=ancho_cm * cm, height=ancho_cm * cm * h / w), Paragraph(pie, S["cap"])])


def pie_pagina(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D5DEE5")); canvas.line(2 * cm, 1.6 * cm, A4[0] - 2 * cm, 1.6 * cm)
    canvas.setFont("DV", 7.5); canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(2 * cm, 1.1 * cm, "Reconocimiento del alfabeto manual LSC · MediaPipe + LSTM")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


def portada(canvas, doc):
    W, H = A4
    canvas.saveState()
    canvas.setFillColor(colors.HexColor(NAVY)); canvas.rect(0, H - 12.8 * cm, W, 12.8 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor(TEAL)); canvas.rect(0, H - 13.2 * cm, W, 0.4 * cm, stroke=0, fill=1)
    for cx, cy, r, a in [(W - 2.5 * cm, H - 3 * cm, 3.6 * cm, 0.18), (W - 5 * cm, H - 8.5 * cm, 2.2 * cm, 0.12),
                         (W - 1.2 * cm, H - 10 * cm, 1.4 * cm, 0.22)]:
        canvas.setFillColor(colors.HexColor(TEAL)); canvas.setFillAlpha(a); canvas.circle(cx, cy, r, stroke=0, fill=1)
    canvas.restoreState()


# ───────────────────────── Análisis de datos ─────────────────────────
def analisis_balance(conteo):
    L = conteo[LETRAS].astype(float)
    if L.sum() == 0:
        return None
    media, cv = L.mean(), L.std(ddof=0) / L.mean()
    veredicto = "balanceado" if cv < 0.10 else ("moderadamente desbalanceado" if cv < 0.25 else "desbalanceado")
    sub = [c for c in LETRAS if L[c] < 0.5 * media]
    baj = [c for c in LETRAS if 0.5 * media <= L[c] < 0.8 * media]
    return dict(total=int(L.sum()), media=media, cv=cv, mx=(L.idxmax(), int(L.max())), mn=(L.idxmin(), int(L.min())),
                ratio=L.max() / max(L.min(), 1), veredicto=veredicto, sub=sub, baj=baj)


def analisis_confusion(cm, res):
    v = cm.values.astype(float)
    off = v.copy(); np.fill_diagonal(off, 0)
    pares = sorted([(off[i, j], cm.index[i], cm.columns[j]) for i in range(len(v)) for j in range(len(v)) if off[i, j] > 0], reverse=True)[:5]
    rec = {cm.index[i]: v[i, i] / v[i].sum() for i in range(len(v)) if v[i].sum() > 0}
    peores = sorted(rec.items(), key=lambda t: t[1])[:3]
    rep = res["reporte"]
    txt = [f"Exactitud global en prueba: <b>{res['exactitud_prueba']:.1%}</b> sobre {int(v.sum())} secuencias. "
           f"F1 macro = {rep['macro avg']['f1-score']:.3f} y F1 ponderado = {rep['weighted avg']['f1-score']:.3f}; "
           "si el macro es claramente menor que el ponderado, las clases con pocos ejemplos rinden peor."]
    if pares:
        txt.append("Confusiones más frecuentes (real → predicha): " +
                   "; ".join(f"{a} → {b} ({int(n)})" for n, a, b in pares) +
                   ". Conviene revisar si esas parejas comparten configuración de mano o si la ejecución en los datos es inconsistente.")
    else:
        txt.append("No hubo confusiones entre clases en el conjunto de prueba; con pocos participantes esto debe leerse con cautela.")
    txt.append("Clases con menor recall: " + ", ".join(f"{c} ({r:.0%})" for c, r in peores) + ".")
    return txt


# ───────────────────────── Construcción del documento ─────────────────────────
def construir():
    df, res, mc = cargar_estado()
    conteo = df.groupby("letra").size().reindex(CLASES, fill_value=0)
    an = analisis_balance(conteo)
    hay_datos = len(df) > 0
    f_bal, f_mue, f_pip = fig_balance(conteo), fig_muestras(df), fig_pipeline()
    f_arq, total_par = fig_arquitectura()
    f_cur, f_cm = fig_curvas(res), fig_confusion(mc)
    ahora = datetime.now()

    doc = SimpleDocTemplate(str(INFORME_PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=2.2 * cm, title="Reconocimiento del alfabeto manual LSC",
                            author="Lloreda Gonzalez, Zerpa Puentes")
    st = []

    # Portada
    st += [Spacer(1, 1.1 * cm),
           Paragraph("INFORME TÉCNICO · DATASET Y MODELO", est("k", fontName="DV-B", fontSize=9, textColor=colors.HexColor("#8EE3D8"))),
           Spacer(1, 0.5 * cm),
           Paragraph("Reconocimiento del alfabeto manual de la Lengua de Señas Colombiana",
                     est("t", fontName="DV-B", fontSize=26, leading=32, textColor=colors.white)),
           Spacer(1, 0.45 * cm),
           Paragraph("Prototipo con cámara en tiempo real · MediaPipe + redes LSTM · dataset LSC70",
                     est("s", fontSize=11.5, leading=16, textColor=colors.HexColor("#CFE9EE"))),
           Spacer(1, 5.4 * cm),
           Paragraph("Integrantes", est("a", fontName="DV-B", fontSize=9, textColor=colors.HexColor(TEAL))),
           Paragraph("Emili Dayana Lloreda Gonzalez<br/>Diego Alejandro Zerpa Puentes", est("n", fontSize=12.5, leading=19)),
           Spacer(1, 0.5 * cm),
           Paragraph("Institución Universitaria Pascual Bravo · Sede Robledo<br/>Matemáticas discretas · Profesor León Marín<br/>Medellín, 2026",
                     est("i", fontSize=10, leading=15, textColor=colors.HexColor(MUTED))),
           Spacer(1, 1.2 * cm)]
    estado = (f"{len(df)} secuencias en la base de datos · modelo entrenado: {'sí' if res else 'no'} · "
              f"generado el {ahora:%d/%m/%Y %H:%M}")
    st += caja("Este documento se genera automáticamente desde la base de datos y los resultados del entrenamiento "
               "(python generar_informe.py). Las secciones o figuras que dependen de datos aún inexistentes aparecen "
               "marcadas como <b>PENDIENTE</b>; el informe no inventa cifras. " + f"<br/><br/><b>Estado:</b> {estado}.",
               GOLD if not (hay_datos and res) else TEAL, "Estado del informe")
    st.append(PageBreak())

    # ── 1
    st += titulo("1", "Ficha técnica y origen del dataset")
    st.append(P("<b>Origen: híbrido.</b> La base de datos del proyecto combina (a) imágenes del dataset público <b>LSC70</b> "
                "(Universidad del Cauca), convertidas a secuencias de puntos de la mano, y (b) capturas propias con la cámara del "
                "computador, necesarias para la clase <i>REPOSO</i> y para evaluar el sistema en las condiciones reales de uso."))
    st.append(P("Dataset de partida: LSC70", "h2"))
    st.append(tabla([["Característica", "Detalle"],
                     ["Referencia", "Muñoz Galindez, Villota Coral y Vargas Cañas (2025). <i>The dynamic Colombian sign language dataset for basic conversation LSC70</i>. Data in Brief, 58, 111213. DOI 10.1016/j.dib.2024.111213"],
                     ["Repositorio", "Mendeley Data, DOI 10.17632/9ssyn8tff5.2 (uso libre en la comunidad investigadora)"],
                     ["Contenido", "35.208 imágenes de 47 señas (alfabeto, números y palabras) realizadas por 70 voluntarios no expertos"],
                     ["Estructura", "Transiciones de 6 fotogramas; carpetas por subconjunto, voluntario, seña y fotograma (nombre tipo «Per + n.º + etiqueta + n.º de fotograma»)"],
                     ["Partes", "LSC70AN: alfabeto y números, cuerpo completo, 640×480 px · LSC70ANH: mano dominante, 120×120 px · LSC70W: palabras, 640×480 px"],
                     ["Formato", "JPG a color (OpenCV las decodifica en BGR y se convierten a RGB antes de MediaPipe)"],
                     ["Captura", "Celular, fondo claro, iluminación y vestimenta no controladas; señas validadas por expertos de la Universidad del Cauca"],
                     ["Parte usada", "<b>LSC70AN</b> (27 letras). Se prioriza sobre LSC70ANH porque el recorte de 120×120 px ofrece menos detalle al detector de manos; es una decisión de diseño que debe verificarse con la tasa de detección."]],
                    [3.2, 13.8]))
    st.append(Spacer(1, 8))
    st.append(P("Volumen y formato de la base de datos derivada", "h2"))
    if hay_datos:
        fuentes = []
        for f, g in df.groupby("fuente"):
            orig = 6 if str(f).upper().startswith("LSC70") else SEQ_LEN
            sin = g["fotogramas_sin_mano"].mean()
            fuentes.append([f, len(g), g["participante"].nunique(), f"{sin:.2f} de {orig} ({sin / orig:.1%})"])
        tam = sum((SEQ_DIR / a).stat().st_size for a in df["archivo"] if (SEQ_DIR / a).exists()) / 1e6
        st.append(tabla([["Fuente", "Secuencias", "Participantes", "Fotogramas sin mano (media)"]] + fuentes, [4.5, 3, 3.5, 6]))
        st.append(Spacer(1, 6))
        st.append(P(f"Total: <b>{len(df)}</b> secuencias de <b>{df['participante'].nunique()}</b> participantes y "
                    f"{df.groupby(['participante', 'sesion']).ngroups} sesiones. Cada secuencia es un archivo <b>.npy</b> "
                    f"(float32) de forma <b>({SEQ_LEN}, {N_FEATURES})</b>, unos {tam:.1f} MB en total. "
                    "Espacio de color: no aplica a las secuencias (son coordenadas); las imágenes de origen son a color."))
    else:
        st += caja("Aún no hay secuencias en data/metadata.csv. Tras importar LSC70 y capturar datos propios, esta sección "
                   "mostrará el total de secuencias, participantes, sesiones, tamaño en disco y la tasa de fotogramas sin detección.",
                   GOLD, "PENDIENTE")
        st.append(P(f"Formato previsto de cada ejemplo: archivo <b>.npy</b> float32 de forma <b>({SEQ_LEN}, {N_FEATURES})</b>; "
                    "los metadatos se guardan en <b>data/metadata.csv</b>."))

    # ── 2
    st += titulo("2", "Distribución y variabilidad de las clases")
    st.append(figura(f_bal, 17, "Figura 1. Secuencias por clase (27 letras + REPOSO). La línea punteada es la media de las 27 letras.", "Balanceo de datos"))
    if an:
        mitad = len(CLASES) // 2
        filas = [["Clase", "Tipo", "N", "%", "Clase", "Tipo", "N", "%"]]
        for i in range(mitad):
            r = []
            for c in (CLASES[i], CLASES[i + mitad]):
                r += [c, tipo_clase(c), int(conteo[c]), f"{conteo[c] / max(len(df), 1):.1%}"]
            filas.append(r)
        st.append(tabla(filas, [2.1, 2.2, 1.8, 2.0] * 2))
        st.append(Spacer(1, 6))
        txt = (f"Entre las 27 letras hay en promedio {an['media']:.0f} secuencias por clase (coeficiente de variación {an['cv']:.1%}). "
               f"La clase con más ejemplos es <b>{an['mx'][0]}</b> ({an['mx'][1]}) y la de menos <b>{an['mn'][0]}</b> ({an['mn'][1]}); "
               f"razón máx/mín = {an['ratio']:.2f}. Diagnóstico: el dataset está <b>{an['veredicto']}</b> "
               "(criterio: CV &lt; 10% balanceado; &lt; 25% moderado; resto desbalanceado). ")
        txt += ("Subrepresentadas (&lt; 50% de la media): <b>" + ", ".join(an["sub"]) + "</b>. ") if an["sub"] else "Ninguna letra está por debajo del 50% de la media. "
        if an["baj"]: txt += "Ligeramente por debajo (50–80%): " + ", ".join(an["baj"]) + ". "
        txt += f"La clase REPOSO tiene {int(conteo[REPOSO])} secuencias y se interpreta aparte, porque no existe en LSC70 y debe grabarse."
        st.append(P(txt))
    else:
        st += caja("El conteo por letra, el diagnóstico de balanceo y la identificación de clases subrepresentadas se calculan "
                   "automáticamente cuando existan datos.", GOLD, "PENDIENTE")

    st.append(P("Señas estáticas vs. dinámicas", "h2"))
    st.append(P(f"LSC70 marca como dinámicas <b>{', '.join(DINAMICAS)}</b>; las otras 21 letras son estáticas. En esta base de datos "
                "<b>ambos tipos se almacenan con el mismo formato</b>, así el clasificador no depende de una lista fija de letras en movimiento:"))
    st += vinietas([f"<b>Estáticas:</b> una pose mantenida; la secuencia de {SEQ_LEN} fotogramas es casi constante.",
                    "<b>Dinámicas:</b> la secuencia conserva el orden temporal. El vector incluye la posición absoluta de la muñeca, que permite capturar trayectorias, además de la forma de la mano.",
                    f"<b>LSC70 (6 fotogramas) → {SEQ_LEN}:</b> cada transición se remuestrea por interpolación lineal. Es una aproximación: respeta el orden y la forma del gesto, pero no su velocidad real.",
                    "<b>Capturas propias:</b> se graban directamente 30 fotogramas, con cuenta regresiva de 3 s."])
    if hay_datos:
        tp = conteo[LETRAS].groupby([tipo_clase(c) for c in LETRAS]).agg(["sum", "mean"])
        din = tp.loc["dinámica"] if "dinámica" in tp.index else None
        est_ = tp.loc["estática"] if "estática" in tp.index else None
        if din is not None and est_ is not None:
            st.append(P(f"En la base actual: letras estáticas, {int(est_['sum'])} secuencias ({est_['mean']:.0f} por letra); "
                        f"dinámicas, {int(din['sum'])} ({din['mean']:.0f} por letra)."))
    st.append(P("Control de sesgo y variabilidad", "h2"))
    st += vinietas(["<b>Sujetos:</b> LSC70 aporta 70 voluntarios no expertos; las capturas propias añaden los participantes del equipo, con ID anónimo.",
                    "<b>Iluminación y vestimenta:</b> según los autores de LSC70 no fueron controladas, lo que introduce variabilidad útil. En capturas propias se registra la condición en la columna <i>condiciones</i>.",
                    "<b>Fondos:</b> LSC70 usa fondo claro, por lo que la variabilidad de fondo es baja; el sistema final debe probarse con otros fondos.",
                    "<b>Tono de piel, tamaño de manos y accesorios:</b> la descripción consultada de LSC70 no reporta estos atributos, por lo que <b>no puede afirmarse</b> diversidad en ellos. Como el modelo usa geometría de puntos (no píxeles) normalizada por tamaño de mano, la dependencia directa del color de piel es menor, pero la <i>detección</i> de MediaPipe sí puede variar; por eso se mide la tasa de fotogramas sin mano por participante."])
    if hay_datos:
        d = df.copy(); d["tasa"] = d["fotogramas_sin_mano"] / np.where(d["fuente"].astype(str).str.upper().str.startswith("LSC70"), 6, SEQ_LEN)
        peor = d.groupby("participante")["tasa"].mean().sort_values(ascending=False).head(5)
        st.append(tabla([["Participantes con más fallos de detección", "Tasa media de fotogramas sin mano"]] +
                        [[p_, f"{t:.1%}"] for p_, t in peor.items()], [8, 6]))
        conds = df["condiciones"].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique()
        st.append(P(f"Condiciones de captura distintas registradas: <b>{conds}</b>.", "peq"))

    # ── 3
    st += titulo("3", "Preprocesamiento, aumentación y partición")
    st.append(figura(f_pip, 17, "Figura 2. Recorrido de un dato, desde el fotograma hasta la letra.", "Preparación de datos"))
    st += vinietas(["<b>Lectura y limpieza:</b> se descartan fotogramas ilegibles y secuencias con más del 30% de fotogramas sin mano detectada.",
                    "<b>Lateralidad:</b> para LSC70 se decide automáticamente si reflejar la imagen, de modo que las etiquetas de mano coincidan con las de la cámara web (ver «Aumentación»).",
                    "<b>Detección:</b> MediaPipe Hands (hasta 2 manos) entrega 21 puntos (x, y, z) por mano. MediaPipe redimensiona internamente la imagen, por lo que no se aplica un <i>resizing</i> manual: LSC70AN entra a 640×480.",
                    "<b>Normalización geométrica:</b> cada punto se expresa relativo a la muñeca y se divide entre la mayor distancia (x, y) de la mano; así el vector no depende de la posición, la distancia a la cámara ni el tamaño de la mano.",
                    f"<b>Normalización de píxeles (0–1):</b> no aplica al modelo final, porque la LSTM no recibe píxeles sino coordenadas; si se usara una línea base CNN (p. ej. MobileNetV2) las imágenes se escalarían dividiendo entre 255.",
                    f"<b>Secuencia:</b> {SEQ_LEN} fotogramas por ejemplo; los de LSC70 se remuestrean desde 6."])
    st.append(tabla([["Componente del vector", "Dimensión", "Contenido"],
                     ["Puntos relativos por mano", "63", "21 puntos × (x, y, z), relativos a la muñeca y escalados"],
                     ["Muñeca absoluta por mano", "2", "(x, y) en la imagen, entre 0 y 1 (movimiento global)"],
                     ["Mano en ceros", "—", "Si una ranura no tiene mano, todo su bloque vale 0"],
                     ["Total por fotograma", str(N_FEATURES), "2 manos × 65 valores"],
                     ["Total por ejemplo", f"{SEQ_LEN} × {N_FEATURES}", f"{SEQ_LEN * N_FEATURES} valores float32"]], [5, 3, 9]))
    st.append(Spacer(1, 8))
    st.append(P("Data augmentation y control de lateralidad", "h2"))
    st.append(tabla([["Técnica", "Parámetros", "Aplicación"],
                     ["Rotación en el plano", "±10°", "Sobre (x, y) relativos; simula cámara ladeada"],
                     ["Escala (≈ zoom)", "±10%", "Sobre los puntos relativos"],
                     ["Ruido gaussiano", "σ = 0,01", "Solo manos presentes; simula imprecisión del detector"],
                     ["Brillo / contraste", "No aplica", "El modelo no ve píxeles; la variación de luz ya está en las capturas reales"]], [4.2, 3.2, 9.6]))
    st.append(Spacer(1, 5))
    st.append(P("Opcional (<i>python entrenar.py --aumentar</i>): añade 2 copias aumentadas <b>solo al conjunto de entrenamiento</b>; validación y prueba nunca se aumentan. "
                "<b>Lateralidad:</b> toda mano detectada como izquierda se refleja horizontalmente, de modo que una persona zurda y una diestra producen el mismo tipo de vector. "
                "Por eso no se usa el volteo como aumentación (duplicaría el efecto y mezclaría señas con su reflejo). Limitación: depende de que la etiqueta izquierda/derecha de MediaPipe sea correcta, lo cual se verifica en la importación de LSC70."))
    st.append(P("Estrategia de partición", "h2"))
    if res:
        p_ = res["particion"]
        st.append(tabla([["Conjunto", "Secuencias", "% real", "% objetivo", "Grupos"],
                         *[[k.capitalize(), p_["n_secuencias"][k], f"{p_['porcentaje'][k]:.1f}%", f"{p_['objetivo'][k]}%", len(p_["grupos"][k])] for k in ("train", "val", "test")]],
                        [3.5, 3.2, 3, 3.3, 4]))
        st.append(Spacer(1, 5))
        st.append(P(f"Método: partición <b>por {p_['modo']}</b> (semilla {p_['semilla']}), objetivo 70/15/15. Una persona completa pertenece a un único conjunto, "
                    "de modo que la prueba mide la generalización a personas nuevas y no la memorización de un individuo."))
    else:
        st += caja("Objetivo declarado: <b>70% entrenamiento, 15% validación, 15% prueba</b>, con partición <b>por participante</b> "
                   "(por sesión si hay menos de 3 participantes), semilla 42. Los porcentajes reales se calculan sobre secuencias al "
                   "ejecutar entrenar.py; pueden diferir un poco porque cada participante aporta distinto número de ejemplos.", GOLD, "PENDIENTE (porcentajes exactos)")

    # ── 4
    st += titulo("4", "Arquitectura y funcionamiento de la red neuronal")
    st.append(P("Justificación", "h2"))
    st.append(P("El sistema es <b>híbrido</b>. Primero, MediaPipe (modelos convolucionales preentrenados para localizar la palma y regresar 21 puntos) convierte cada imagen en geometría. "
                "Después, una <b>red LSTM</b> propia clasifica la secuencia de geometrías. Se eligió una LSTM sobre puntos, y no una CNN sobre imágenes completas, por tres razones: "
                "(1) varias letras se distinguen por el movimiento, que una imagen aislada no contiene; (2) los antecedentes consultados muestran que añadir el componente temporal mejora la diferenciación de señas (VGG16 estático 67% frente a VGG16+LSTM 76% en Muñoz-Galindez y Vargas-Cañas, 2023; 90% en letras con MediaPipe+LSTM en Rivera-Vásquez y González-Serrano, 2025); "
                "(3) trabajar con 130 valores por fotograma, en vez de píxeles, hace el entrenamiento ligero y reduce la dependencia del fondo y la ropa. "
                "MobileNetV2 con aprendizaje por transferencia (Lum et al., 2020, 98,67% en imágenes estáticas) queda como línea base posible para letras estáticas, no como arquitectura principal. "
                "Estas cifras son de otros conjuntos de datos y no se trasladan a este prototipo."))
    st.append(figura(f_arq, 12.5, "Figura 3. Diagrama de capas de la red de clasificación (generado desde config.py, la misma fuente que usa el entrenamiento)."))
    st.append(P("Recorrido del dato dentro del sistema", "h2"))
    st += vinietas(["<b>Bordes y geometría de los dedos.</b> Ocurre en MediaPipe, no en la LSTM: sus capas convolucionales detectan primero bordes y texturas, luego partes de dedos y finalmente la forma completa de la mano, y entregan 21 puntos. La LSTM trabaja ya con esa geometría.",
                    "<b>Reducción de dimensión e invarianza.</b> En MediaPipe, el <i>pooling</i>/strides reducen la dimensión espacial. En nuestra parte, la normalización (muñeca, escala, mano derecha) da invarianza a posición, tamaño y lateralidad; la primera LSTM procesa 30 pasos y la tercera resume toda la secuencia en un vector de 64 valores, con lo que se vuelve tolerante a pequeños desfases en el tiempo. Dropout (0,3) reduce el sobreajuste. La invarianza <i>no</i> se aplica al movimiento propio de la letra, que es información que se quiere conservar.",
                    "<b>Unificación y Softmax.</b> Las capas densas combinan el resumen temporal en 64 y luego 32 características, y la capa final produce un valor z<sub>k</sub> por clase. Softmax lo convierte en probabilidad: p<sub>k</sub> = exp(z<sub>k</sub>) / Σ<sub>j</sub> exp(z<sub>j</sub>), con Σ p<sub>k</sub> = 1. La letra estimada es la de mayor p<sub>k</sub>; en tiempo real solo se acepta si p ≥ 0,80 y se repite en 3 predicciones seguidas."])
    st.append(P("Cada celda LSTM controla su memoria con tres compuertas (olvido f, entrada i y salida o): c<sub>t</sub> = f<sub>t</sub>·c<sub>t-1</sub> + i<sub>t</sub>·g<sub>t</sub> y h<sub>t</sub> = o<sub>t</sub>·tanh(c<sub>t</sub>), "
                "donde g<sub>t</sub> es el candidato a nueva memoria. Esto permite recordar cómo empezó un gesto cuando se llega al final.", "peq"))

    # ── 5
    st += titulo("5", "Configuración del entrenamiento y evaluación")
    st.append(P("Hiperparámetros", "h2"))
    h = res["hiperparametros"] if res else {}
    st.append(tabla([["Elemento", "Valor", "Justificación"],
                     ["Optimizador", f"Adam (tasa {LR})", "Adapta la tasa por parámetro y converge bien en LSTM con pocos datos; es el usado por el antecedente colombiano."],
                     ["Función de pérdida", "Entropía cruzada categórica", f"Clasificación multiclase excluyente ({len(CLASES)} clases, etiquetas one-hot) con salida Softmax."],
                     ["Regularización", "Dropout 0,3 · EarlyStopping", "Dropout apaga neuronas al azar; EarlyStopping (paciencia 15 sobre val_loss, restaura los mejores pesos) corta cuando deja de mejorar la validación."],
                     ["Tamaño de lote / épocas", f"{h.get('lote', 32)} / máx. {h.get('epocas_max', 150)}", "Lote pequeño por el tamaño moderado del dataset."],
                     ["Aumentación", "Sí" if h.get("aumentar") else ("No" if res else "Opcional"), "Solo en entrenamiento (sección 3)."],
                     ["Parámetros", f"{h.get('parametros', total_par):,}".replace(",", "."), "Modelo pequeño: baja exigencia de GPU y respuesta rápida."]], [3.6, 4.2, 9.2]))
    st.append(Spacer(1, 6))
    if res:
        st.append(P(f"Se ejecutaron {res['epocas_ejecutadas']} épocas; la mejor fue la {res['mejor_epoca']}."))
    st.append(figura(f_cur, 16, "Figura 4. Curvas de aprendizaje. Una brecha grande entre entrenamiento y validación indica sobreajuste."))
    st.append(P("Métricas: matriz de confusión y reporte de clasificación", "h2"))
    st.append(P("La <b>matriz de confusión</b> cuenta, para cada letra real (fila), qué letra predijo el modelo (columna); la diagonal son los aciertos. "
                "<b>Precisión</b> = VP/(VP+FP): de lo que el modelo llamó «A», cuánto era A. <b>Recall</b> = VP/(VP+FN): de todas las A reales, cuántas encontró. "
                "<b>F1</b> es su media armónica. Se reportan exactitud global, métricas por clase y promedios macro (cada clase pesa igual) y ponderado."))
    st.append(figura(f_cm, 13.5, "Figura 5. Matriz de confusión final sobre el conjunto de prueba (color = proporción por fila; número = conteo)."))
    if res and mc is not None:
        for t in analisis_confusion(mc, res): st.append(P(t))
        rep = res["reporte"]
        filas = [["Clase", "Precisión", "Recall", "F1", "Soporte"]]
        for c in mc.index:
            r = rep[c]; filas.append([c, f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1-score']:.2f}", int(r["support"])])
        for k in ("macro avg", "weighted avg"):
            r = rep[k]; filas.append([f"<b>{k}</b>", f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1-score']:.2f}", int(r["support"])])
        st.append(Spacer(1, 4)); st.append(tabla(filas, [4, 3, 3, 3, 3]))
        st.append(P(f"Tiempo medio de inferencia por secuencia (lotes en CPU/GPU del entrenamiento): {res['ms_por_secuencia']:.1f} ms. "
                    "Este valor no sustituye la medición con cámara en vivo (reconocer.py).", "peq"))
    else:
        st += caja("La interpretación analítica (exactitud, F1 macro/ponderado, confusiones principales, clases con menor recall) "
                   "y la tabla por clase se generan al ejecutar: <b>python entrenar.py</b> y luego <b>python generar_informe.py</b>.",
                   GOLD, "PENDIENTE")

    # ── 6
    st += titulo("6", "Dificultades a superar")
    st.append(tabla([["Dificultad", "Por qué importa", "Estrategia"],
                     ["Diferencia entre LSC70 y la cámara web", "LSC70 son fotos de celular con 6 fotogramas; la cámara entrega video continuo de 30 fotogramas. Un buen resultado en LSC70 puede no repetirse en vivo.",
                      "Capturas propias en webcam, prueba separada con personas nuevas y medición de la exactitud en tiempo real."],
                     ["Letras dinámicas con 6 fotogramas", "G, H, J, Ñ, S y Z tienen muy pocos instantes del movimiento; la interpolación a 30 no recupera la velocidad real.", "Complementar con capturas propias de esas letras y revisar su recall por separado."],
                     ["Señas parecidas entre sí", "Pocas letras difieren en un detalle de dedos o de movimiento y tienden a confundirse.", "Analizar la matriz de confusión, añadir ejemplos de las parejas conflictivas y ajustar la secuencia."],
                     ["Participantes no expertos", "Los voluntarios de LSC70 no son hablantes expertos; una ejecución imprecisa contamina las etiquetas (los autores indican validación experta del dataset).", "Revisar muestras visuales (Figura de muestras) y descartar ejemplos dudosos."],
                     ["Falla de detección de la mano", "Poca luz, manos parcialmente fuera de cuadro o baja resolución producen fotogramas vacíos.", "Registrar la tasa de fallos por participante, descartar secuencias con más de 30% sin mano y mostrar aviso en vivo."],
                     ["Lateralidad y espejo", "Si las etiquetas izquierda/derecha están invertidas en el dataset, el modelo aprende una mano y se evalúa con otra.", "Decisión automática de espejo al importar y reflejo de manos izquierdas."],
                     ["Clase REPOSO inexistente en LSC70", "Sin ejemplos de reposo, el sistema asignaría una letra a cualquier movimiento.", "Grabar abundante reposo y transiciones; umbral de confianza 0,80 y estabilidad de 3 predicciones."],
                     ["Pocos participantes propios", "Con una sola persona la evaluación no demuestra generalización.", "Partición por persona, reportar cuántos participantes se evaluaron y declarar la limitación."],
                     ["Reproducibilidad y versiones", "MediaPipe y TensorFlow cambian de API entre versiones.", "Versiones fijadas en requirements.txt y semilla fija."]], [3.8, 6.7, 6.5]))

    st.append(P("Referencias", "h2"))
    for r in ["Lum, K. Y., Goh, Y. H., &amp; Lee, Y. B. (2020). American sign language recognition based on MobileNetV2. <i>Advances in Science, Technology and Engineering Systems Journal, 5</i>(6), 481–488. https://doi.org/10.25046/aj050657",
              "Mora-Zarate, J. E., Garzón-Castro, C. L., &amp; Castellanos-Rivillas, J. A. (2025). LSC-54: A landmark-based dataset for colombian sign language. <i>Data in Brief, 63</i>, 112145. https://doi.org/10.1016/j.dib.2025.112145",
              "Muñoz Galindez, J. A., Villota Coral, L. V., &amp; Vargas Cañas, R. (2025). The dynamic Colombian sign language dataset for basic conversation LSC70. <i>Data in Brief, 58</i>, 111213. https://doi.org/10.1016/j.dib.2024.111213 · Mendeley Data: https://doi.org/10.17632/9ssyn8tff5.2",
              "Muñoz-Galindez, J. A., &amp; Vargas-Cañas, R. (2023). Modelo de interpretación de lengua de señas colombiano usando inteligencia artificial. <i>Revista de Investigación, Desarrollo e Innovación, 13</i>(2), 357–366. https://doi.org/10.19053/20278306.v13.n2.2023.16840",
              "Rivera-Vásquez, D. F., &amp; González-Serrano, C. (2025). Reconocimiento de la lengua de señas colombiana mediante redes neuronales con memoria a largo y corto plazo. <i>Revista Facultad de Ingeniería, 34</i>(71), e18059."]:
        st.append(Paragraph(r, est("r", fontSize=7.8, leading=11, leftIndent=12, firstLineIndent=-12, spaceAfter=3)))
    st.append(Spacer(1, 6))
    st += caja("1) python crear_estructura.py · 2) python importar_lsc70.py --ruta &lt;LSC70AN&gt; · 3) python capturar_datos.py --participante P01 (REPOSO y letras propias) · "
               "4) python verificar_datos.py · 5) python entrenar.py --aumentar · 6) python generar_informe.py", TEAL, "Cómo regenerar este informe")

    # Muestras visuales (figura obligatoria) tras sección 3: se inserta antes de la sección 4
    idx4 = next(i for i, f in enumerate(st) if isinstance(f, Spacer) and i + 1 < len(st) and isinstance(st[i + 1], Paragraph)
                and "4</font>" in st[i + 1].text)
    st[idx4:idx4] = [figura(f_mue, 17, "Figura 2b. Secuencias procesadas: 21 puntos por mano en el primer (claro), intermedio y último fotograma (oscuro). "
                                       "En letras dinámicas la forma cambia entre fotogramas.", "Muestras visuales del dataset procesado")]
    doc.build(st, onFirstPage=lambda c, d: (portada(c, d), pie_pagina(c, d)), onLaterPages=pie_pagina)
    print(f"Informe generado: {INFORME_PDF}")


if __name__ == "__main__":
    construir()
