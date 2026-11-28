"""
L'optimisation avec les réseaux de neurones — version PyTorch (M2)
Lancement :  python -m streamlit run app_cours_optimisation_pytorch.py

Dans chaque partie :
  - un schéma montre le neurone ou le réseau utilisé ;
  - le programme Python est affiché : c'est EXACTEMENT lui qui est exécuté ;
  - quand on change un réglage, le programme change, et l'application montre les lignes modifiées.
Les questions sont dans la fiche distribuée à part.
"""

import contextlib
import difflib
import io
import math
import traceback

import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Optimisation et réseaux de neurones", layout="wide")

VERT, ROUGE, BLEU, ORANGE, GRIS = "#27ae60", "#c0392b", "#2c6fbb", "#e67e22", "#7f8c8d"
ECHELLE = [[0, "#d6e4f5"], [0.5, "#ffffff"], [1, "#f5c6c0"]]     # bleu (0) -> rouge (1)


def fr(x, n=3):
    try:
        if not math.isfinite(float(x)):
            return "—"
    except (TypeError, ValueError):
        return "—"
    return f"{float(x):.{n}f}".replace(".", ",")


def gabarit(texte, **v):
    """Remplace <<nom>> par la valeur correspondante dans le texte d'un programme."""
    for k, val in v.items():
        texte = texte.replace(f"<<{k}>>", str(val))
    return texte.strip("\n") + "\n"


# ===========================================================================
# Exécution et affichage des programmes
# ===========================================================================
@st.cache_data(show_spinner="Le programme tourne…")
def executer(code, apres="", donnees=None):
    """Exécute le programme, puis le code `apres` (caché, propre à l'application) qui remplit RESULTAT."""
    ns = {}
    if donnees:
        ns.update({k: np.asarray(v) for k, v in donnees.items()})
    sortie = io.StringIO()
    try:
        with contextlib.redirect_stdout(sortie), np.errstate(all="ignore"):
            exec(code, ns)
            if apres:
                exec(apres, ns)
        return dict(ok=True, sortie=sortie.getvalue(), res=ns.get("RESULTAT", {}))
    except Exception:
        return dict(ok=False, sortie=sortie.getvalue(), erreur=traceback.format_exc(limit=2), res={})


def changements(avant, apres):
    """Liste des lignes modifiées : (numéro de ligne dans le nouveau programme, avant, maintenant)."""
    a, b = avant.splitlines(), apres.splitlines()
    res = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if op == "equal":
            continue
        n = max(i2 - i1, j2 - j1)
        for k in range(n):
            av = " ".join(a[i1 + k].split()) if i1 + k < i2 else "(nouvelle ligne)"
            ap = " ".join(b[j1 + k].split()) if j1 + k < j2 else "(ligne supprimée)"
            res.append((j1 + k + 1 if j1 + k < j2 else j2, av, ap))
    return res


def sortie_programme(r):
    """Ce qu'affiche le programme : placé sous les réglages, à côté de la figure."""
    if r["sortie"]:
        st.markdown("**Ce qu'affiche le programme :**")
        st.code(r["sortie"].rstrip()[-3000:], language="text")
    elif not r["ok"]:
        st.error("Le programme s'est arrêté sur une erreur (voir plus bas).")


def programme(code, cle, r, titre="Le programme"):
    """Affiche le programme, les lignes qui viennent de changer et ce qu'il affiche."""
    precedent = st.session_state.get(f"code_{cle}")
    if precedent is not None and precedent != code:
        st.session_state[f"diff_{cle}"] = changements(precedent, code)
    st.session_state[f"code_{cle}"] = code
    st.markdown(f"**{titre}**")
    diff = st.session_state.get(f"diff_{cle}")
    if diff:
        lignes = ["| Ligne | Avant | Maintenant |", "| --- | --- | --- |"]
        for num, av, ap in diff:
            av, ap = av.replace("|", "\\|"), ap.replace("|", "\\|")
            lignes.append(f"| {num} | `{av}` | `{ap}` |")
        st.markdown("**Votre dernier réglage a modifié le programme :**\n\n" + "\n".join(lignes))
    st.code(code, language="python", line_numbers=True)
    if not r["ok"]:
        st.error("Le programme s'est arrêté sur une erreur :")
        st.code(r["erreur"], language="text")
    st.download_button("Télécharger ce programme", code, file_name=f"{cle}.py", key=f"tel_{cle}")


# ===========================================================================
# Schémas (SVG)
# ===========================================================================
def _texte(x, y, t, taille=13, coul="#222", ancre="middle", gras=False):
    g = "bold" if gras else "normal"
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{taille}" fill="{coul}" text-anchor="{ancre}" '
            f'font-family="sans-serif" font-weight="{g}">{t}</text>')


def _fleche_defs():
    return ('<defs><marker id="fl" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto" markerUnits="userSpaceOnUse">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>')


def svg_neurone(entrees, poids, biais, act, sortie=None, largeur=680, hauteur=230):
    """Un neurone détaillé : entrées → poids → somme + biais → activation → sortie."""
    s = [f'<svg width="{largeur}" height="{hauteur}" viewBox="0 0 {largeur} {hauteur}">', _fleche_defs()]
    n = len(entrees)
    cx, cy = 300, hauteur / 2
    for i, ((nom, val), w) in enumerate(zip(entrees, poids)):
        y = hauteur / (n + 1) * (i + 1)
        s.append(f'<rect x="20" y="{y - 18}" width="110" height="36" rx="6" fill="#eef3fb" stroke="{BLEU}"/>')
        s.append(_texte(75, y + 5, nom if val is None else f"{nom} = {fr(val, 2)}"))
        coul = BLEU if w >= 0 else ROUGE
        s.append(f'<line x1="130" y1="{y}" x2="{cx - 34}" y2="{cy}" stroke="{coul}" '
                 f'stroke-width="{1 + min(4, abs(w))}" marker-end="url(#fl)"/>')
        s.append(_texte((130 + cx - 34) / 2, (y + cy) / 2 - 8, f"× {fr(w, 2)}", 13, coul, gras=True))
    s.append(f'<circle cx="{cx}" cy="{cy}" r="32" fill="#fff8e7" stroke="{ORANGE}" stroke-width="2"/>')
    s.append(_texte(cx, cy + 7, "Σ", 22, gras=True))
    s.append(_texte(cx, cy + 52, f"+ biais {fr(biais, 2)}", 13, ORANGE, gras=True))
    s.append(f'<line x1="{cx + 32}" y1="{cy}" x2="{cx + 90}" y2="{cy}" stroke="#555" marker-end="url(#fl)"/>')
    s.append(_texte(cx + 61, cy - 8, "z", 13))
    s.append(f'<rect x="{cx + 92}" y="{cy - 24}" width="130" height="48" rx="8" fill="#f4ecf7" stroke="#8e44ad"/>')
    s.append(_texte(cx + 157, cy + 5, act, 13, gras=True))
    s.append(f'<line x1="{cx + 222}" y1="{cy}" x2="{cx + 262}" y2="{cy}" stroke="#555" marker-end="url(#fl)"/>')
    s.append(_texte(cx + 268, cy + 5, "F" if sortie is None else f"F = {sortie}", 15, ancre="start", gras=True))
    s.append("</svg>")
    return "".join(s)


def svg_reseau(tailles, entrees=None, acts=None, poids=None, biais=None, valeurs=None, noms_couches=None,
               largeur=620, hauteur=280, max_noeuds=8, liens=None):
    """Réseau en couches. poids[l] : matrice (taille l, taille l+1) ; valeurs[l] : valeurs des neurones."""
    s = [f'<svg width="{largeur}" height="{hauteur}" viewBox="0 0 {largeur} {hauteur}">']
    L = len(tailles)
    xs = [70 + (largeur - 140) * l / (L - 1) for l in range(L)]
    pos = []
    for l, n in enumerate(tailles):
        m = n if n <= max_noeuds else max_noeuds
        h = hauteur - 70
        pos.append([(xs[l], 25 + h * (i + 0.5) / m) for i in range(m)])
    ecart = min((hauteur - 70) / min(max(n, 1), max_noeuds) for n in tailles)
    r = min(20, ecart / 2.4)
    maxw = max((np.max(np.abs(p)) for p in poids), default=1) if poids else 1
    nb_aretes = sum(len(pos[l]) * len(pos[l + 1]) for l in range(L - 1))
    for l in range(L - 1):
        for i, (x1, y1) in enumerate(pos[l]):
            for j, (x2, y2) in enumerate(pos[l + 1]):
                coupe = (tailles[l] > max_noeuds and i == len(pos[l]) - 1) or \
                        (tailles[l + 1] > max_noeuds and j == len(pos[l + 1]) - 1)
                if coupe or (liens is not None and liens[l] is not None and not liens[l][i][j]):
                    continue
                w = poids[l][i][j] if poids else 1.0
                coul = BLEU if w >= 0 else ROUGE
                ep = 0.6 + 3 * abs(w) / (maxw or 1) if poids else 1.2
                s.append(f'<line x1="{x1 + r}" y1="{y1}" x2="{x2 - r}" y2="{y2}" stroke="{coul}" '
                         f'stroke-width="{ep:.2f}" opacity="0.75"/>')
                if poids and nb_aretes <= 8:
                    tx, ty = x1 + r + 0.22 * (x2 - x1 - 2 * r), y1 + 0.22 * (y2 - y1) - 5
                    s.append(_texte(tx, ty, fr(w, 2), 12, coul, gras=True))
    for l, couche in enumerate(pos):
        for i, (x, y) in enumerate(couche):
            if tailles[l] > max_noeuds and i == len(couche) - 1:
                s.append(_texte(x, y + 5, f"⋮ {tailles[l]} au total", 12, gras=True))
                continue
            fond = "#eef3fb" if l == 0 else ("#fff8e7" if l < L - 1 else "#eafaf1")
            s.append(f'<circle cx="{x}" cy="{y}" r="{r:.1f}" fill="{fond}" stroke="#555"/>')
            if l == 0:
                lab = entrees[i] if entrees else f"x{i + 1}"
            else:
                lab = acts[l - 1] if acts else ""
            s.append(_texte(x, y + 4, lab, 11 if r >= 15 else 9, gras=True))
            if valeurs is not None and i < len(valeurs[l]):
                s.append(_texte(x, y - r - 5, fr(valeurs[l][i], 2), 11, "#000"))
            if biais is not None and l > 0 and tailles[l] <= 4:
                s.append(_texte(x, y + r + 14, f"b = {fr(biais[l - 1][i], 2)}", 11, ORANGE))
    if noms_couches:
        for l, nom in enumerate(noms_couches):
            s.append(_texte(xs[l], hauteur - 10, nom, 12, GRIS))
    s.append("</svg>")
    return "".join(s)


def dessin(svg, legende=None):
    st.markdown(f'<div style="text-align:center;overflow-x:auto">{svg}</div>', unsafe_allow_html=True)
    if legende:
        st.caption(legende)


def figure_plan(xs, ys, Z, titre="", points=(), droites=(), hauteur=440, nom_x="x", nom_y="y"):
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=Z, colorscale=ECHELLE, zmin=0, zmax=1, showscale=False,
                               hoverinfo="skip"))
    for (a, b, c), nom, coul in droites:            # droite a x + b y + c = 0
        if abs(b) > 1e-12:
            yy = -(a * xs + c) / b
            ok = (yy >= ys[0]) & (yy <= ys[-1])
            fig.add_trace(go.Scatter(x=xs[ok], y=yy[ok], mode="lines", name=nom,
                                     line=dict(color=coul, width=2, dash="dash")))
        elif abs(a) > 1e-12:
            fig.add_trace(go.Scatter(x=[-c / a] * 2, y=[ys[0], ys[-1]], mode="lines", name=nom,
                                     line=dict(color=coul, width=2, dash="dash")))
    for px, py, nom, coul, symb in points:
        fig.add_trace(go.Scatter(x=px, y=py, mode="markers", name=nom,
                                 marker=dict(color=coul, size=11, symbol=symb, line=dict(width=1, color="black"))))
    fig.update_layout(height=hauteur, title=titre, xaxis=dict(title=nom_x, range=[xs[0], xs[-1]]),
                      yaxis=dict(title=nom_y, range=[ys[0], ys[-1]]), margin=dict(t=50),
                      legend=dict(orientation="h", y=-0.15))
    return fig


ACTIVATIONS = {"heaviside": "Marche()", "sigmoide": "nn.Sigmoid()"}

EVAL2 = """
import numpy as np
import torch


def _F2(X, Y):
    with torch.no_grad():
        e = torch.tensor(np.c_[np.ravel(X), np.ravel(Y)], dtype=torch.float32)
        return modele(e).numpy().reshape(np.shape(X))
"""

GRILLE_PLAN = EVAL2 + """
_xs = np.linspace(<<a>>, <<b>>, <<n>>)
_GX, _GY = np.meshgrid(_xs, _xs)
RESULTAT = {"xs": _xs, "Z": _F2(_GX, _GY)}
"""

st.title("L'optimisation avec les réseaux de neurones — avec PyTorch")
st.caption("Dans chaque partie, le programme affiché est exactement celui qui produit les résultats. "
           "Quand vous changez un réglage, un tableau indique, au-dessus du programme, les lignes modifiées "
           "(numéro de ligne, avant, maintenant).")

onglets = st.tabs(["1. Perceptron", "2. Séparation linéaire", "3. Réseaux", "4. Approximation universelle",
                   "5. Descente de gradient", "6. Lots", "7. Moment et pas", "8. Sous- et sur-apprentissage"])

# ===========================================================================
# 1. Perceptron
# ===========================================================================
P1 = """
import torch
from torch import nn


class Marche(nn.Module):
    # fonction de Heaviside : 1 si z >= 0, 0 sinon
    def forward(self, z):
        return torch.heaviside(z, torch.tensor(1.0, dtype=z.dtype))


couche = nn.Linear(2, 1)                              # partie affine : a1 x + a2 y + a0
with torch.no_grad():
    couche.weight[:] = torch.tensor([[<<a1>>, <<a2>>]])   # poids a1 et a2
    couche.bias[:] = torch.tensor([<<a0>>])               # biais a0

modele = nn.Sequential(couche, <<act>>)    # perceptron = partie affine + activation
print(modele)

entree = torch.tensor([[<<x>>, <<y>>]])
with torch.no_grad():
    z = couche(entree).item()
    F = modele(entree).item()
print(f"z = {z:.2f}   F({<<x>>}, {<<y>>}) = {F:.3f}")
"""

P1B = """
import torch
from torch import nn

alpha, beta = <<alpha>>, <<beta>>
couche = nn.Linear(2, 1)                    # entrées : taille t et poids p
with torch.no_grad():
    couche.weight[:] = torch.tensor([[alpha, -1.0]])   # alpha * t - p
    couche.bias[:] = torch.tensor([beta])              # + beta

# proche de 1 : plutôt une femme ; proche de 0 : plutôt un homme
modele = nn.Sequential(couche, nn.Sigmoid())

personne = torch.tensor([[<<t>>, <<p>>]])
with torch.no_grad():
    print(f"f = {couche(personne).item():.2f}   F = {modele(personne).item():.3f}")
"""

with onglets[0]:
    st.markdown(r"""
Un **perceptron affine** reçoit des entrées, les multiplie par des **poids**, ajoute un **biais**,
puis applique une **fonction d'activation** : $F(x, y) = \Phi(a_1 x + a_2 y + a_0)$.
""")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        act1 = st.radio("Fonction d'activation Φ", ["heaviside", "sigmoide"], horizontal=True, key="act1")
        a1 = st.slider("Poids a₁", -5.0, 5.0, 2.0, 0.1, key="p1a1")
        a2 = st.slider("Poids a₂", -5.0, 5.0, 3.0, 0.1, key="p1a2")
        a0 = st.slider("Biais a₀", -10.0, 10.0, 0.0, 0.5, key="p1a0")
        x1 = st.slider("Point testé : x", -5.0, 5.0, 1.0, 0.5, key="p1x")
        y1 = st.slider("Point testé : y", -5.0, 5.0, -1.0, 0.5, key="p1y")
    code1 = gabarit(P1, act=ACTIVATIONS[act1], nom_act=act1, a1=a1, a2=a2, a0=a0, x=x1, y=y1)
    r1 = executer(code1, gabarit(GRILLE_PLAN, a=-5, b=5, n=161) + "\nRESULTAT['F'] = F")
    with c_d:
        dessin(svg_neurone([("x", x1), ("y", y1)], [a1, a2], a0, "Φ = " + act1,
                           fr(r1["res"].get("F"), 3)), "Le neurone : entrées, poids, somme, biais, activation.")
        if r1["ok"]:
            st.plotly_chart(figure_plan(r1["res"]["xs"], r1["res"]["xs"], r1["res"]["Z"], hauteur=400,
                                        titre="Rouge : F proche de 1 ; bleu : F proche de 0",
                                        droites=[((a1, a2, a0), "frontière", "black")],
                                        points=[([x1], [y1], "point testé", "black", "star")]),
                            width="stretch", key="f1")
    with c_g:
        sortie_programme(r1)
    programme(code1, "perceptron", r1)

    st.divider()
    st.subheader("Homme ou femme ? (données fictives)")
    rng = np.random.default_rng(7)
    tf_, pf_ = rng.normal(1.63, 0.07, 60), rng.normal(60, 9, 60)
    th_, ph_ = rng.normal(1.77, 0.07, 60), rng.normal(77, 10, 60)
    c_g, c_d = st.columns([1, 2])
    with c_g:
        alpha = st.slider("α", 40.0, 100.0, 68.0, 1.0)
        beta = st.slider("β", -80.0, 0.0, -44.0, 1.0)
        t_in = st.number_input("Taille (m)", 1.40, 2.10, 1.77, 0.01)
        p_in = st.number_input("Poids (kg)", 40.0, 120.0, 79.0, 1.0)
    code1b = gabarit(P1B, alpha=alpha, beta=beta, t=t_in, p=p_in)
    apres1b = EVAL2 + """
_ts, _ps = np.linspace(1.4, 2.1, 141), np.linspace(40, 115, 151)
_GT, _GP = np.meshgrid(_ts, _ps)
RESULTAT = {"ts": _ts, "ps": _ps, "Z": _F2(_GT, _GP),
            "bien": int(np.sum(_F2(_tf, _pf) >= 0.5) + np.sum(_F2(_th, _ph) < 0.5))}
"""
    r1b = executer(code1b, apres1b, dict(_tf=tf_, _pf=pf_, _th=th_, _ph=ph_))
    with c_g:
        if r1b["ok"]:
            st.metric("Personnes bien classées", f"{r1b['res']['bien']} / 120")
    with c_d:
        if r1b["ok"]:
            st.plotly_chart(figure_plan(r1b["res"]["ts"], r1b["res"]["ps"], r1b["res"]["Z"], nom_x="taille (m)",
                                        nom_y="poids (kg)", titre="Fond : réponse F du perceptron", hauteur=400,
                                        droites=[((alpha, -1.0, beta), "F = 0,5", "black")],
                                        points=[(tf_, pf_, "femmes", ROUGE, "circle"),
                                                (th_, ph_, "hommes", BLEU, "square"),
                                                ([t_in], [p_in], "personne testée", "black", "star")]),
                            width="stretch", key="f1b")
    with c_g:
        sortie_programme(r1b)
    programme(code1b, "homme_femme", r1b)

# ===========================================================================
# 2. Séparation linéaire
# ===========================================================================
P2 = """
import torch
from torch import nn


class Marche(nn.Module):
    # fonction de Heaviside : 1 si z >= 0, 0 sinon
    def forward(self, z):
        return torch.heaviside(z, torch.tensor(1.0, dtype=z.dtype))


couche = nn.Linear(2, 1)
with torch.no_grad():
    couche.weight[:] = torch.tensor([[<<a>>, <<b>>]])   # poids de x et de y
    couche.bias[:] = torch.tensor([<<c>>])             # biais
modele = nn.Sequential(couche, Marche())

points = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
attendu = torch.tensor(<<attendu>>, dtype=torch.float32)    # <<op>>
with torch.no_grad():
    sortie = modele(points).flatten()
for (x, y), s, v in zip(points.tolist(), sortie.tolist(), attendu.tolist()):
    print(f"x = {x:.0f}  y = {y:.0f}   perceptron : {s:.0f}   attendu : {v:.0f}")
print("Réussi !" if torch.equal(sortie, attendu) else "Pas encore.")
"""

P2B = """
import torch
from torch import nn


class Marche(nn.Module):
    # fonction de Heaviside : 1 si z >= 0, 0 sinon
    def forward(self, z):
        return torch.heaviside(z, torch.tensor(1.0, dtype=z.dtype))


couche1 = nn.Linear(2, 2)             # couche cachée : 2 neurones
couche2 = nn.Linear(2, 1)             # neurone de sortie
with torch.no_grad():
    couche1.weight[:] = torch.tensor([[1., -1.],      # neurone 1 : x ET (NON y)
                                      [-1., 1.]])     # neurone 2 : (NON x) ET y
    couche1.bias[:] = torch.tensor([-0.5, -0.5])
    couche2.weight[:] = torch.tensor([[1., 1.]])      # sortie : OU
    couche2.bias[:] = torch.tensor([-0.5])
modele = nn.Sequential(couche1, Marche(), couche2, Marche())
print(modele)

points = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
with torch.no_grad():
    for (x, y), F in zip(points.tolist(), modele(points).flatten().tolist()):
        print(f"x = {x:.0f}  y = {y:.0f}   F = {F:.0f}")
"""

with onglets[1]:
    st.markdown(r"""
Deux ensembles sont **linéairement séparables** s'il existe un perceptron affine qui vaut 1 sur l'un
et 0 sur l'autre. Cherchez $F(x, y) = H(a x + b y + c)$ pour chaque opération logique.
""")
    tables = {"x OU y": [0, 1, 1, 1], "x ET y": [0, 0, 0, 1], "x OUex y": [0, 1, 1, 0]}
    pts = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    c_g, c_d = st.columns([1, 2])
    with c_g:
        op = st.radio("Opération", list(tables), horizontal=True)
        a = st.slider("a", -3.0, 3.0, 0.5, 0.1, key="p2a")
        b = st.slider("b", -3.0, 3.0, -1.0, 0.1, key="p2b")
        c = st.slider("c", -3.0, 3.0, 0.3, 0.1, key="p2c")
    code2 = gabarit(P2, a=a, b=b, c=c, attendu=tables[op], op=op)
    r2 = executer(code2, gabarit(GRILLE_PLAN, a=-0.5, b=1.5, n=161))
    cible = np.array(tables[op])
    with c_d:
        dessin(svg_neurone([("x", None), ("y", None)], [a, b], c, "Heaviside"), "Le perceptron utilisé.")
        if r2["ok"]:
            st.plotly_chart(figure_plan(r2["res"]["xs"], r2["res"]["xs"], r2["res"]["Z"], hauteur=380,
                                        titre="Fond rouge : F = 1", droites=[((a, b, c), "frontière", "black")],
                                        points=[(pts[cible == 1, 0], pts[cible == 1, 1], "doit valoir 1", ROUGE, "square"),
                                                (pts[cible == 0, 0], pts[cible == 0, 1], "doit valoir 0", BLEU, "circle")]),
                            width="stretch", key="f2")
    with c_g:
        sortie_programme(r2)
    programme(code2, "porte_logique", r2)

    st.divider()
    st.subheader("Le OU exclusif avec deux couches")
    r2b = executer(P2B.strip() + "\n", gabarit(GRILLE_PLAN, a=-0.5, b=1.5, n=161))
    c_g, c_d = st.columns(2)
    with c_g:
        dessin(svg_reseau([2, 2, 1], entrees=["x", "y"], acts=["H", "H"],
                          poids=[np.array([[1, -1], [-1, 1]]), np.array([[1], [1]])],
                          biais=[[-0.5, -0.5], [-0.5]], noms_couches=["entrées", "couche cachée", "sortie"]),
              "Bleu : poids positif ; rouge : poids négatif ; l'épaisseur suit la valeur du poids.")
    with c_d:
        if r2b["ok"]:
            st.plotly_chart(figure_plan(r2b["res"]["xs"], r2b["res"]["xs"], r2b["res"]["Z"], hauteur=360,
                                        titre="x OUex y",
                                        droites=[((1, -1, -0.5), "neurone 1", "black"), ((-1, 1, -0.5), "neurone 2", GRIS)],
                                        points=[(pts[[1, 2], 0], pts[[1, 2], 1], "doit valoir 1", ROUGE, "square"),
                                                (pts[[0, 3], 0], pts[[0, 3], 1], "doit valoir 0", BLEU, "circle")]),
                            width="stretch", key="f2b")
    with c_g:
        sortie_programme(r2b)
    programme(P2B.strip() + "\n", "ou_exclusif", r2b)

# ===========================================================================
# 3. Réseaux et ensembles réalisables
# ===========================================================================
P3 = """
import torch
from torch import nn


class Marche(nn.Module):
    # fonction de Heaviside : 1 si z >= 0, 0 sinon
    def forward(self, z):
        return torch.heaviside(z, torch.tensor(1.0, dtype=z.dtype))


couche1 = nn.Linear(2, 2)
couche2 = nn.Linear(2, 1)
with torch.no_grad():
    couche1.weight[:] = torch.tensor([[2., -1.],      # s1 = ReLU(2x - y)
                                      [-3., 2.]])     # s2 = ReLU(-3x + 2y)
    couche1.bias[:] = torch.tensor([0., 0.])
    couche2.weight[:] = torch.tensor([[4., 5.]])      # 4 s1 + 5 s2 - 1
    couche2.bias[:] = torch.tensor([-1.])
modele = nn.Sequential(couche1, nn.ReLU(), couche2, Marche())

entree = torch.tensor([[<<x>>, <<y>>]])
with torch.no_grad():
    s = torch.relu(couche1(entree))[0]
    print(f"s1 = {s[0]:.1f}   s2 = {s[1]:.1f}   4 s1 + 5 s2 - 1 = {4 * s[0] + 5 * s[1] - 1:.1f}"
          f"   F = {modele(entree).item():.0f}")
"""

P3B = """
import torch
from torch import nn


class Marche(nn.Module):
    # fonction de Heaviside : 1 si z >= 0, 0 sinon
    def forward(self, z):
        return torch.heaviside(z, torch.tensor(1.0, dtype=z.dtype))


def neurones_polygone(sommets):
    # un neurone (a, b, c) par côté, orienté pour valoir 1 à l'intérieur du polygone convexe
    sommets = torch.tensor(sommets)
    centre = sommets.mean(dim=0)
    neurones = []
    for i in range(len(sommets)):
        (x1, y1), (x2, y2) = sommets[i].tolist(), sommets[(i + 1) % len(sommets)].tolist()
        a, b = y2 - y1, x1 - x2
        c = -(a * x1 + b * y1)
        if a * centre[0] + b * centre[1] + c < 0:      # le centre doit être du côté positif
            a, b, c = -a, -b, -c
        neurones.append((a, b, c))
    return neurones


A = neurones_polygone(<<A>>)
"""

with onglets[2]:
    st.markdown(r"""
Un **réseau de neurones** enchaîne des couches. Exemple : deux neurones ReLU,
puis un neurone de sortie à marche. Retrouvez que $F(4, 7) = 1$.
""")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        x3 = st.number_input("x", -10.0, 10.0, 4.0, 1.0, key="x3")
        y3 = st.number_input("y", -10.0, 10.0, 7.0, 1.0, key="y3")
    code3 = gabarit(P3, x=x3, y=y3)
    r3 = executer(code3, gabarit(GRILLE_PLAN, a=-10, b=10, n=201))
    s1, s2 = max(0.0, 2 * x3 - y3), max(0.0, -3 * x3 + 2 * y3)
    with c_g:
        dessin(svg_reseau([2, 2, 1], entrees=["x", "y"], acts=["ReLU", "H"],
                          poids=[np.array([[2, -3], [-1, 2]]), np.array([[4], [5]])], biais=[[0, 0], [-1]],
                          valeurs=[[x3, y3], [s1, s2], [float(4 * s1 + 5 * s2 - 1 >= 0)]],
                          noms_couches=["entrées", "couche cachée", "sortie"], largeur=440, hauteur=260),
              "Les nombres au-dessus des neurones sont leurs valeurs pour le point choisi.")
    with c_d:
        if r3["ok"]:
            st.plotly_chart(figure_plan(r3["res"]["xs"], r3["res"]["xs"], r3["res"]["Z"], hauteur=420,
                                        titre="Partition du plan (rouge : F = 1)",
                                        droites=[((2, -1, 0), "2x − y = 0", "black"), ((-3, 2, 0), "−3x + 2y = 0", GRIS)],
                                        points=[([x3], [y3], "point testé", "black", "star")]),
                            width="stretch", key="f3a")
    with c_g:
        sortie_programme(r3)
    programme(code3, "reseau_relu", r3)

    st.divider()
    st.subheader("Construire un ensemble réalisable")
    st.markdown("Un polygone convexe à n côtés : n neurones (un par côté), puis un neurone « ET ». "
                "Pour deux polygones, on ajoute un neurone « OU », « ET » ou « NON ».")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        tA = st.text_input("Sommets du polygone A (convexe)", "(1, 1), (8, 2), (3, 8)")
        tB = st.text_input("Sommets du polygone B (convexe)", "(4, 0), (9, 0), (9, 5), (4, 5)")
        operation = st.radio("Ensemble réalisé", ["A", "A ∪ B", "A ∩ B", "A \\ B"], horizontal=True)

    def lire(txt):
        try:
            v = eval("[" + txt + "]", {"__builtins__": {}})
            v = [tuple(float(c) for c in p) for p in v]
            return v if len(v) >= 3 and all(len(p) == 2 for p in v) else None
        except Exception:
            return None

    SA, SB = lire(tA), lire(tB)
    if SA is None or (operation != "A" and SB is None):
        st.error("Sommets illisibles : écrivez au moins trois points, par exemple (1, 1), (8, 2), (3, 8).")
    else:
        nA, nB = len(SA), len(SB) if SB else 0
        suite = []
        if operation == "A":
            suite += ["cotes = A", "",
                      "couche1 = nn.Linear(2, len(cotes))             # un neurone par côté",
                      "couche2 = nn.Linear(len(cotes), 1)             # neurone ET",
                      "with torch.no_grad():",
                      "    couche1.weight[:] = torch.tensor([[a, b] for a, b, c in cotes])",
                      "    couche1.bias[:] = torch.tensor([c for a, b, c in cotes])",
                      "    couche2.weight[:] = 1.0",
                      "    couche2.bias[:] = -len(cotes)",
                      "modele = nn.Sequential(couche1, Marche(), couche2, Marche())"]
            nb = nA + 1
        else:
            regle = {"A ∪ B": ("[[1., 1.]]", "-1.", "OU"), "A ∩ B": ("[[1., 1.]]", "-2.", "ET"),
                     "A \\ B": ("[[1., -1.]]", "-1.", "A ET (NON B)")}[operation]
            suite += [f"B = neurones_polygone({SB})", "cotes = A + B", "nA, nB = len(A), len(B)", "",
                      "couche1 = nn.Linear(2, nA + nB)                # un neurone par côté de A et de B",
                      "couche2 = nn.Linear(nA + nB, 2)                # un neurone ET pour A, un pour B",
                      f"couche3 = nn.Linear(2, 1)                      # neurone de sortie : {regle[2]}",
                      "with torch.no_grad():",
                      "    couche1.weight[:] = torch.tensor([[a, b] for a, b, c in cotes])",
                      "    couche1.bias[:] = torch.tensor([c for a, b, c in cotes])",
                      "    couche2.weight[:] = torch.tensor([[1.] * nA + [0.] * nB,      # ET des côtés de A",
                      "                                      [0.] * nA + [1.] * nB])     # ET des côtés de B",
                      "    couche2.bias[:] = torch.tensor([-nA, -nB])",
                      f"    couche3.weight[:] = torch.tensor({regle[0]})",
                      f"    couche3.bias[:] = torch.tensor([{regle[1]}])",
                      "modele = nn.Sequential(couche1, Marche(), couche2, Marche(), couche3, Marche())"]
            nb = nA + nB + 3
        suite += ["print(modele)", "print(\"Neurones des côtés de A (a, b, c) :\")", "for n in A:",
                  "    print(\"  \", tuple(round(v, 2) for v in n))",
                  f"print(\"Nombre total de neurones : {nb}\")"]
        code3b = gabarit(P3B, A=SA) + "\n".join(suite) + "\n"
        r3b = executer(code3b, gabarit(GRILLE_PLAN, a=-1, b=11, n=241))
        with c_g:
            if operation == "A":
                dessin(svg_reseau([2, nA, 1], entrees=["x", "y"], acts=["H", "ET"],
                                  noms_couches=["entrées", "un neurone par côté", "sortie"], largeur=420, hauteur=260))
            else:
                lien = [None, [[i < nA, i >= nA] for i in range(nA + nB)], None]
                lab = {"A ∪ B": "OU", "A ∩ B": "ET", "A \\ B": "H"}[operation]
                dessin(svg_reseau([2, nA + nB, 2, 1], entrees=["x", "y"], acts=["H", "ET", lab],
                                  noms_couches=["entrées", "côtés de A et B", "A et B", "sortie"],
                                  largeur=440, hauteur=300, liens=lien))
        with c_d:
            if r3b["ok"]:
                st.plotly_chart(figure_plan(r3b["res"]["xs"], r3b["res"]["xs"], r3b["res"]["Z"], hauteur=440,
                                            titre=f"Ensemble {operation} (rouge : F = 1)"),
                                width="stretch", key="f3b")
        with c_g:
            sortie_programme(r3b)
        programme(code3b, "polygones", r3b)

# ===========================================================================
# 4. Approximation universelle
# ===========================================================================
P4 = """
import numpy as np
import torch
from torch import nn


class Marche(nn.Module):
    # fonction de Heaviside : 1 si z >= 0, 0 sinon
    def forward(self, z):
        return torch.heaviside(z, torch.tensor(1.0, dtype=z.dtype))

def f(x):
    return np.cos(2 * x) + x * np.sin(3 * x) + np.sqrt(x)


n = <<n>>                                     # nombre de sous-intervalles de [2, 10]
bords = np.linspace(2, 10, n + 1)
hauteurs = f((bords[:-1] + bords[1:]) / 2)    # hauteur de chaque créneau : f au milieu
fin = bords[1:].copy()
fin[-1] += 1e-9                               # le dernier créneau contient aussi x = 10
PENTE = <<pente>>

# Couche cachée : 2n neurones ; pour le créneau k, une marche montante en bords[k]
# (neurone 2k) et une marche descendante en fin[k] (neurone 2k + 1)
couche1 = nn.Linear(1, 2 * n, dtype=torch.float64)    # calculs en double précision
couche2 = nn.Linear(2 * n, 1, dtype=torch.float64)    # neurone de sortie : somme pondérée
with torch.no_grad():
    couche1.weight[:] = PENTE
    couche1.bias[0::2] = torch.tensor(-PENTE * bords[:-1])
    couche1.bias[1::2] = torch.tensor(-PENTE * fin)
    couche2.weight[0, 0::2] = torch.tensor(hauteurs)     # + hauteur
    couche2.weight[0, 1::2] = torch.tensor(-hauteurs)    # - hauteur
    couche2.bias[:] = 0.0
modele = nn.Sequential(couche1, <<act>>, couche2)

x = np.linspace(2, 10, 4001)
with torch.no_grad():
    Fx = modele(torch.tensor(x).reshape(-1, 1)).numpy().ravel()
print(f"{2 * n} neurones cachés ; erreur maximale |f - F| = {np.max(np.abs(Fx - f(x))):.3f}")
"""

with onglets[3]:
    st.markdown(r"""
On approche $f(x) = \cos(2x) + x\sin(3x) + \sqrt{x}$ sur $[2, 10]$ par une fonction en escalier.
Chaque **créneau** est une marche montante moins une marche descendante, soit deux neurones.
""")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        n4 = st.slider("Nombre de sous-intervalles n", 1, 300, 10)
        lisse = st.checkbox("Remplacer la marche par une sigmoïde σ(k z)")
        k4 = st.select_slider("Pente k de la sigmoïde", [1, 2, 5, 10, 20, 50, 100], value=10, disabled=not lisse)
        dessin(svg_reseau([1, 2 * n4, 1], entrees=["x"], acts=["σ" if lisse else "H", "id"], max_noeuds=7,
                          noms_couches=["entrée", f"{2 * n4} neurones", "sortie"], largeur=380, hauteur=280))
    code4 = gabarit(P4, n=n4, pente=k4 if lisse else 1,
                    act="nn.Sigmoid()" if lisse else "Marche()")
    r4 = executer(code4, "RESULTAT = {'x': x, 'f': f(x), 'F': Fx}")
    with c_d:
        if r4["ok"]:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=r4["res"]["x"], y=r4["res"]["f"], name="f", line=dict(color="black", width=2)))
            fig.add_trace(go.Scatter(x=r4["res"]["x"], y=r4["res"]["F"], name="réseau", line=dict(color=ROUGE)))
            fig.update_layout(height=430, xaxis_title="x", legend=dict(orientation="h", y=-0.15), margin=dict(t=20))
            st.plotly_chart(fig, width="stretch", key="f4")
    with c_g:
        sortie_programme(r4)
    programme(code4, "approximation", r4)

# ===========================================================================
# 5. Descente de gradient : l'exemple rouge / bleu
# ===========================================================================
P5 = """
import torch
from torch import nn

# ronds bleus (z = 0) puis carrés rouges (z = 1)
X = torch.tensor([[0, 3], [1, 1.5], [0, 2], [1, 2.5], [2, 3], [3, 4], [2, 2.2], [4, 3], [0.5, 1.5], [3, 3.5],
                  [1, 1], [2, 0.5], [3, 1], [4, 2], [3, 2.75], [2, 1], [4, 1], [5, 2], [1, 0.3], [5, 3]])
z = torch.tensor([0.] * 10 + [1.] * 10).reshape(-1, 1)

couche = nn.Linear(2, 1)
with torch.no_grad():
    couche.weight[:] = torch.tensor([[<<a0>>, <<b0>>]])   # a et b de départ
    couche.bias[:] = torch.tensor([<<c0>>])               # c de départ
modele = nn.Sequential(couche, nn.Sigmoid())           # F(x, y) = sigma(a x + b y + c)
erreur = nn.MSELoss()                                  # E = moyenne des (F - z)^2
optimiseur = torch.optim.SGD(modele.parameters(), lr=<<delta>>)   # pas delta
ITERATIONS = <<k>>

historique = []
for k in range(ITERATIONS + 1):
    optimiseur.zero_grad()                 # remet les gradients à zéro
    E = erreur(modele(X), z)
    E.backward()                           # calcule le gradient de E (rétropropagation)
    P = couche.weight[0].tolist() + [couche.bias.item()]
    g = couche.weight.grad[0].tolist() + [couche.bias.grad.item()]
    historique.append((P, g, E.item()))
    if k < 3 or k == ITERATIONS:
        print(f"k = {k}   P = ({P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f})"
              f"   grad E = ({g[0]:.4f}, {g[1]:.4f}, {g[2]:.4f})   E = {E.item():.4f}")
    if k < ITERATIONS:
        optimiseur.step()                  # P <- P - delta * grad E
"""

with onglets[4]:
    st.markdown(r"""
On cherche $F(x, y) = \sigma(a x + b y + c)$ qui vaut presque 0 sur les ronds bleus et presque 1 sur les
carrés rouges, en minimisant $E(a, b, c) = \frac{1}{N}\sum_i \big(F(x_i, y_i) - z_i\big)^2$ par
**descente de gradient** : $P_{k+1} = P_k - \delta\, \nabla E(P_k)$.
""")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        a0_ = st.number_input("a de départ", -10.0, 10.0, 0.0, 0.5)
        b0_ = st.number_input("b de départ", -10.0, 10.0, 1.0, 0.5)
        c0_ = st.number_input("c de départ", -10.0, 10.0, -2.0, 0.5)
        delta = st.select_slider("Pas δ", [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0], value=1.0)
        k5 = st.select_slider("Nombre d'itérations", [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
                              value=10)
    code5 = gabarit(P5, a0=a0_, b0=b0_, c0=c0_, delta=delta, k=k5)
    apres5 = """
import numpy as np
_xs, _ys = np.linspace(-0.5, 5.5, 151), np.linspace(-0.5, 4.5, 126)
_GX, _GY = np.meshgrid(_xs, _ys)
_P = np.array(historique[-1][0])
RESULTAT = {"P": _P, "E": np.array([h[2] for h in historique]), "xs": _xs, "ys": _ys,
            "Z": 1 / (1 + np.exp(-(_P[0] * _GX + _P[1] * _GY + _P[2]))),
            "X": X.numpy(), "z": z.numpy().ravel()}
"""
    r5 = executer(code5, apres5)
    with c_g:
        if r5["ok"]:
            P = r5["res"]["P"]
            dessin(svg_neurone([("x", None), ("y", None)], [P[0], P[1]], P[2], "sigmoïde", largeur=560, hauteur=200),
                   f"Le neurone après {k5} itérations.")
    with c_d:
        if r5["ok"]:
            R = r5["res"]
            st.plotly_chart(figure_plan(R["xs"], R["ys"], R["Z"], hauteur=400,
                                        titre=f"Après {k5} itérations : fond = F, tirets = droite F = 0,5",
                                        droites=[((P[0], P[1], P[2]), "F = 0,5", "black")],
                                        points=[(R["X"][R["z"] == 0, 0], R["X"][R["z"] == 0, 1], "ronds bleus (z = 0)", BLEU, "circle"),
                                                (R["X"][R["z"] == 1, 0], R["X"][R["z"] == 1, 1], "carrés rouges (z = 1)", ROUGE, "square")]),
                            width="stretch", key="f5")
            fig = go.Figure(go.Scatter(x=np.arange(len(R["E"])), y=R["E"], mode="lines+markers" if k5 <= 50 else "lines"))
            fig.update_layout(height=220, xaxis_title="itération k", yaxis_title="E", margin=dict(t=10))
            st.plotly_chart(fig, width="stretch", key="f5b")
    with c_g:
        sortie_programme(r5)
    programme(code5, "descente", r5)

# ===========================================================================
# 6. Lots
# ===========================================================================
P6 = """
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

# Données : N points autour de la droite y = 1,5 x - 4
rng = np.random.default_rng(3)
N = 200
x = np.sort(rng.uniform(0, 10, N))
y = 1.5 * x - 4 + rng.normal(0, 2, N)
<<norm>>
donnees = TensorDataset(torch.tensor(x, dtype=torch.float32).reshape(-1, 1),
                        torch.tensor(y, dtype=torch.float32).reshape(-1, 1))

# Réglages
K = <<K>>                 # taille d'un lot (batch_size)
EPOQUES = <<ep>>
PAS = <<pas>>
MELANGER = <<mel>>        # mélanger les points à chaque époque
lots = DataLoader(donnees, batch_size=K, shuffle=MELANGER, generator=torch.Generator().manual_seed(<<graine>>))

modele = nn.Linear(1, 1)                  # y = a x + b
with torch.no_grad():
    modele.weight[:] = -1.0               # a de départ
    modele.bias[:] = 10.0                 # b de départ
erreur = nn.MSELoss()
optimiseur = torch.optim.SGD(modele.parameters(), lr=PAS)

chemin = [(modele.weight.item(), modele.bias.item())]
for epoque in range(EPOQUES):
    for x_lot, y_lot in lots:             # un lot de K points
        optimiseur.zero_grad()
        erreur(modele(x_lot), y_lot).backward()   # gradient calculé sur le lot
        optimiseur.step()
        chemin.append((modele.weight.item(), modele.bias.item()))
    if not abs(chemin[-1][0]) + abs(chemin[-1][1]) < 1e6:
        print("La descente diverge : le pas est trop grand.")
        break

a, b = chemin[-1]
print(f"{len(chemin) - 1} mises à jour ({len(lots)} par époque) ; a = {a:.3f}, b = {b:.3f}")
"""

with onglets[5]:
    st.markdown(r"""
Pour voir le chemin suivi, on prend un problème à **deux paramètres** : la droite $y = a x + b$ la plus proche de
$N = 200$ points, qui minimise $E(a, b) = \frac1N \sum (a x_i + b - y_i)^2$. À chaque mise à jour, le gradient est
calculé sur un **lot** de $K$ points. Une **époque** est un passage complet sur les $N$ points.
""")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        K6 = st.select_slider("Taille d'un lot K (batch_size)", [1, 5, 20, 50, 200], value=20)
        ep6 = st.select_slider("Nombre d'époques", [1, 2, 5, 10, 20, 50], value=10)
        eta6 = st.select_slider("Pas", [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1.0], value=0.01)
        norm6 = st.checkbox("Normaliser x (centrer, réduire)")
        mel6 = st.checkbox("Mélanger les points à chaque époque", value=True)
        comparer = st.checkbox("Comparer avec K = 1, K = 20 et K = N (mêmes réglages)")
        g6 = st.number_input("Tirage", 0, 99, 0, key="g6")
        dessin(svg_reseau([1, 1], entrees=["x"], acts=["id"], poids=[np.array([[1.0]])], largeur=260, hauteur=120),
               "Le « réseau » : un neurone, sans activation (y = a x + b).")

    def code6(K):
        return gabarit(P6, K=K, ep=ep6, pas=eta6, mel=mel6, graine=g6,
                       norm="x = (x - x.mean()) / x.std()     # normalisation de x\n" if norm6 else "")

    apres6 = "RESULTAT = {'chemin': np.array(chemin, dtype=float), 'x': x, 'y': y, 'N': N, 'K': K}"
    reglages = [(1, BLEU), (20, ORANGE), (200, ROUGE)] if comparer else [(K6, ROUGE)]
    res6 = {K: executer(code6(K), apres6) for K, _ in reglages}
    with c_d:
        if all(r["ok"] for r in res6.values()):
            x, y = res6[reglages[0][0]]["res"]["x"], res6[reglages[0][0]]["res"]["y"]
            A_opt, B_opt = np.polyfit(x, y, 1)
            tous = np.vstack([r["res"]["chemin"] for r in res6.values()] + [[(A_opt, B_opt)]])
            tous = tous[np.all(np.abs(tous) < 1e3, axis=1)]
            ga = np.linspace(min(tous[:, 0].min(), A_opt - 1) - 0.2, max(tous[:, 0].max(), A_opt + 1) + 0.2, 160)
            gb = np.linspace(min(tous[:, 1].min(), B_opt - 2) - 0.5, max(tous[:, 1].max(), B_opt + 2) + 0.5, 160)
            GA, GB = np.meshgrid(ga, gb)
            EE = GA ** 2 * np.mean(x * x) + 2 * GA * GB * np.mean(x) + GB ** 2 - 2 * GA * np.mean(x * y) \
                - 2 * GB * np.mean(y) + np.mean(y * y)
            fig = go.Figure(go.Contour(x=ga, y=gb, z=np.log10(EE), colorscale="Greys", showscale=False,
                                       contours=dict(coloring="lines"), ncontours=25, hoverinfo="skip"))
            fig2 = go.Figure()
            for K, coul in reglages:
                ch = res6[K]["res"]["chemin"]
                ch = ch[np.all(np.abs(ch) < 1e3, axis=1)]
                pas_aff = max(1, len(ch) // 3000)
                fig.add_trace(go.Scatter(x=ch[::pas_aff, 0], y=ch[::pas_aff, 1], mode="lines+markers", name=f"K = {K}",
                                         line=dict(color=coul, width=1.5), marker=dict(size=3 if len(ch) > 200 else 6)))
                cout = np.mean((np.outer(ch[:, 0], x) + ch[:, 1:2] - y) ** 2, axis=1)
                fig2.add_trace(go.Scatter(x=np.arange(len(cout)) / math.ceil(200 / K), y=cout, name=f"K = {K}",
                                          line=dict(color=coul)))
            fig.add_trace(go.Scatter(x=[A_opt], y=[B_opt], mode="markers", name="minimum",
                                     marker=dict(symbol="x", size=14, color="black")))
            fig.update_layout(height=440, xaxis_title="a", yaxis_title="b", margin=dict(t=30),
                              title="Lignes de niveau de E(a, b) et chemin suivi", legend=dict(orientation="h", y=-0.15))
            fig2.update_layout(height=220, xaxis_title="époques", yaxis=dict(title="E", type="log"), margin=dict(t=10),
                               legend=dict(orientation="h", y=-0.35))
            st.plotly_chart(fig, width="stretch", key="f6")
            st.plotly_chart(fig2, width="stretch", key="f6b")
    r6 = executer(code6(K6), apres6)
    with c_g:
        sortie_programme(r6)
    programme(code6(K6), "lots", r6,
              titre=f"Le programme (K = {K6})" + (" ; les comparaisons ne changent que la ligne K" if comparer else ""))

# ===========================================================================
# 7. Moment et pas
# ===========================================================================
P7 = """
import torch


def E(x):
    return x ** 4 - 3 * x ** 2 + x       # minimum local vers 1,13 ; minimum global vers -1,30


PAS = <<pas>>
MOMENT = <<mu>>
NESTEROV = <<nes>>
ITERATIONS = <<n>>

x = torch.tensor(<<x0>>, requires_grad=True)       # point de départ
optimiseur = torch.optim.SGD([x], lr=PAS, momentum=MOMENT,
                             nesterov=NESTEROV and MOMENT > 0)   # Nesterov demande un moment > 0
chemin = [x.item()]
for k in range(ITERATIONS):
    optimiseur.zero_grad()
    E(x).backward()                      # gradient de E au point x
    optimiseur.step()
    chemin.append(x.item())

print(f"Point d'arrivée : x = {x.item():.3f}   E(x) = {E(x).item():.3f}")
"""

P7B = """
import torch


def E(w):                                # E(u, v) = (u^2 + 25 v^2) / 2 : un ravin
    return (w[0] ** 2 + 25 * w[1] ** 2) / 2


def descente(pas, moment, nesterov, iterations):
    w = torch.tensor([-4.0, 1.0], requires_grad=True)
    optimiseur = torch.optim.SGD([w], lr=pas, momentum=moment, nesterov=nesterov)
    chemin = [w.tolist()]
    for k in range(iterations):
        optimiseur.zero_grad()
        E(w).backward()
        optimiseur.step()
        chemin.append(w.tolist())
    return torch.tensor(chemin)


PAS, ITERATIONS = <<pas>>, <<n>>
sans = descente(PAS, 0.0, False, ITERATIONS)
avec = descente(PAS, 0.9, False, ITERATIONS)
nest = descente(PAS, 0.9, True, ITERATIONS)
for nom, c in (("sans moment", sans), ("moment 0,9", avec), ("Nesterov 0,9", nest)):
    d = c[-1].norm().item()
    print(f"{nom:13s} : " + (f"distance finale au minimum = {d:.4f}" if d < 100 else "la descente diverge"))
"""

P7C = """
import torch

parametre = torch.zeros(1, requires_grad=True)         # un paramètre, pour l'exemple
optimiseur = torch.optim.SGD([parametre], lr=0.001)    # pas de départ
DECAY = <<decay>>
planning = torch.optim.lr_scheduler.LambdaLR(optimiseur, lambda k: 1 / (1 + DECAY * k))

pas = []
for k in range(<<n>> + 1):
    pas.append(optimiseur.param_groups[0]["lr"])       # pas utilisé à l'itération k
    optimiseur.step()
    planning.step()                                    # fait décroître le pas

print(f"Pas après {len(pas) - 1} itérations : {pas[-1]:.7f}  ({100 * (1 - pas[-1] / 0.001):.4f} % de moins)")
"""

with onglets[6]:
    st.markdown(r"""
keras applique la règle suivante, avec un **moment** $\mu$ : $v \leftarrow \mu v - \text{pas} \times \nabla E$,
puis $w \leftarrow w + v$. Avec **Nesterov** : $w \leftarrow w + \mu v - \text{pas} \times \nabla E$.
""")
    st.subheader("a. Un minimum local : le double puits")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        x07 = st.slider("Point de départ x₀", -2.0, 2.0, 2.0, 0.1)
        lr7 = st.select_slider("Pas", [0.001, 0.005, 0.01, 0.02, 0.05], value=0.01, key="lr7")
        mu7 = st.select_slider("Moment μ", [0.0, 0.5, 0.8, 0.9, 0.95], value=0.0, key="mu7")
        nes7 = st.checkbox("Nesterov", key="nes7")
        n7 = st.select_slider("Itérations", [10, 20, 50, 100, 200, 500], value=100, key="n7")
    code7 = gabarit(P7, pas=lr7, mu=mu7, nes=nes7, n=n7, x0=x07)
    r7 = executer(code7, "import numpy as np\nRESULTAT = {'chemin': np.array(chemin)}")
    with c_d:
        if r7["ok"]:
            ch = r7["res"]["chemin"]
            ch = ch[np.abs(ch) < 3]
            xx = np.linspace(-2.1, 2.1, 400)
            fig = go.Figure(go.Scatter(x=xx, y=xx ** 4 - 3 * xx ** 2 + xx, line=dict(color="black"), name="E(x)"))
            fig.add_trace(go.Scatter(x=ch, y=ch ** 4 - 3 * ch ** 2 + ch, mode="markers+lines", name="itérés",
                                     marker=dict(size=6, color=np.arange(len(ch)), colorscale="Reds"),
                                     line=dict(color=ROUGE, width=0.5)))
            fig.update_layout(height=360, xaxis_title="x", margin=dict(t=20), legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch", key="f7a")
    with c_g:
        sortie_programme(r7)
    programme(code7, "double_puits", r7)

    st.subheader("b. Un ravin")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        lr7b = st.select_slider("Pas", [0.01, 0.02, 0.05, 0.07, 0.08], value=0.05, key="lr7b")
        n7b = st.select_slider("Itérations", [10, 20, 50, 100], value=50, key="n7b")
    code7b = gabarit(P7B, pas=lr7b, n=n7b)
    r7b = executer(code7b, "RESULTAT = {'sans': sans.numpy(), 'avec': avec.numpy(), 'nest': nest.numpy()}")
    with c_d:
        if r7b["ok"]:
            uu, vv = np.linspace(-4.5, 1.5, 120), np.linspace(-1.3, 1.3, 120)
            U, V = np.meshgrid(uu, vv)
            fig = go.Figure(go.Contour(x=uu, y=vv, z=0.5 * (U ** 2 + 25 * V ** 2), colorscale="Greys", showscale=False,
                                       contours=dict(coloring="lines"), ncontours=20, hoverinfo="skip"))
            for cle, nom, coul in (("sans", "sans moment", BLEU), ("avec", "moment 0,9", ORANGE), ("nest", "Nesterov 0,9", ROUGE)):
                c = r7b["res"][cle]
                fig.add_trace(go.Scatter(x=c[:, 0], y=c[:, 1], mode="lines+markers", name=nom,
                                         line=dict(color=coul), marker=dict(size=4)))
            fig.update_layout(height=360, xaxis_title="u", yaxis_title="v", margin=dict(t=20),
                              xaxis=dict(range=[-4.5, 1.5]), yaxis=dict(range=[-1.3, 1.3]),
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch", key="f7b")
    with c_g:
        sortie_programme(r7b)
    programme(code7b, "ravin", r7b)

    st.subheader("c. La décroissance du pas")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        dec7 = st.select_slider("decay", [1e-7, 1e-5, 1e-4, 1e-3, 1e-2], value=1e-7, format_func=lambda d: f"{d:g}")
        it7 = st.select_slider("Nombre d'itérations", [100, 1000, 4000, 10000], value=4000)
    code7c = gabarit(P7C, decay=f"{dec7:g}", n=it7)
    r7c = executer(code7c, "import numpy as np\nRESULTAT = {'k': np.arange(len(pas)), 'pas': np.array(pas)}")
    with c_d:
        if r7c["ok"]:
            fig = go.Figure(go.Scatter(x=r7c["res"]["k"], y=r7c["res"]["pas"], line=dict(color=ROUGE)))
            fig.update_layout(height=260, xaxis_title="itération k", yaxis=dict(title="pas", range=[0, 0.00105]),
                              margin=dict(t=10))
            st.plotly_chart(fig, width="stretch", key="f7c")
    with c_g:
        sortie_programme(r7c)
    programme(code7c, "decroissance", r7c)

# ===========================================================================
# 8. Sous- et sur-apprentissage
# ===========================================================================
P8 = """
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(<<graine>>)
rng = np.random.default_rng(<<graine>>)


def f(x):
    return np.cos(2 * x) + x * np.sin(3 * x) + np.sqrt(x) - 2


# Données d'apprentissage (avec bruit) et de test (sans bruit, jamais vues pendant l'apprentissage)
N, BRUIT = <<N>>, <<bruit>>
x = np.sort(rng.uniform(0, 5, N))
y = f(x) + rng.normal(0, BRUIT, N)
x_test = np.linspace(0, 5, 300)
X, Y = (torch.tensor(v, dtype=torch.float32).reshape(-1, 1) for v in (x, y))
X_test = torch.tensor(x_test, dtype=torch.float32).reshape(-1, 1)
Y_test = torch.tensor(f(x_test), dtype=torch.float32).reshape(-1, 1)

# Réseau : 1 entrée, une couche cachée tanh, 1 sortie linéaire
NEURONES = <<h>>
modele = nn.Sequential(nn.Linear(1, NEURONES), nn.Tanh(), nn.Linear(NEURONES, 1))
print(modele)

# Méthode du gradient
EPOQUES = <<ep>>
K = <<K>>                                    # batch_size
PAS = <<pas>>
MOMENT = <<mu>>
NESTEROV = <<nes>>
lots = DataLoader(TensorDataset(X, Y), batch_size=K, shuffle=True)
erreur = nn.MSELoss()
optimiseur = torch.optim.SGD(modele.parameters(), lr=PAS, momentum=MOMENT,
                             nesterov=NESTEROV and MOMENT > 0)

erreurs_app, erreurs_test = [], []
for epoque in range(EPOQUES):
    for x_lot, y_lot in lots:
        optimiseur.zero_grad()
        erreur(modele(x_lot), y_lot).backward()     # rétropropagation
        optimiseur.step()
    with torch.no_grad():
        erreurs_app.append(erreur(modele(X), Y).item())
        erreurs_test.append(erreur(modele(X_test), Y_test).item())
    if not erreurs_app[-1] < 1e6:
        print("L'apprentissage diverge : le pas est trop grand.")
        break

print(f"{len(erreurs_app)} époques, {len(erreurs_app) * len(lots)} mises à jour des poids")
print(f"Erreur d'apprentissage : {erreurs_app[-1]:.4f}   erreur de test : {erreurs_test[-1]:.4f}")
"""
MAX_MAJ = 20000

with onglets[7]:
    st.markdown(r"""
On approche $f(x) = \cos(2x) + x\sin(3x) + \sqrt{x} - 2$ sur $[0, 5]$
avec une couche cachée (tanh) et un neurone de sortie linéaire. L'erreur de **test** est calculée sur 300 points
que le réseau ne voit pas pendant l'apprentissage.
""")
    c_g, c_d = st.columns([1, 2])
    with c_g:
        N8 = st.select_slider("Nombre de points d'apprentissage", [8, 15, 30, 100], value=100)
        bruit8 = st.select_slider("Bruit sur les données", [0.0, 0.1, 0.3, 0.5], value=0.0)
        h8 = st.select_slider("Neurones cachés", [1, 2, 5, 10, 20, 50], value=10)
        ep8 = st.select_slider("Époques", [100, 500, 1000, 2000, 4000, 10000], value=4000)
        K8 = st.select_slider("batch_size", ["1", "10", "N"], value="N")
        lr8 = st.select_slider("Pas (learning_rate)", [0.0001, 0.001, 0.01, 0.05, 0.1], value=0.001)
        mu8 = st.select_slider("Moment", [0.0, 0.5, 0.9], value=0.9, key="mu8")
        nes8 = st.checkbox("Nesterov", value=True, key="nes8")
        g8 = st.number_input("Tirage", 0, 99, 0, key="g8")
        K8n = N8 if K8 == "N" else int(K8)
        ep8_eff = min(ep8, MAX_MAJ // math.ceil(N8 / K8n))
        if ep8_eff < ep8:
            st.warning(f"Pour garder un calcul rapide, le programme est limité à {ep8_eff} époques.")
        dessin(svg_reseau([1, h8, 1], entrees=["x"], acts=["tanh", "id"], max_noeuds=8,
                          noms_couches=["entrée", f"{h8} neurones", "sortie"], largeur=360, hauteur=280))
    code8 = gabarit(P8, graine=g8, N=N8, bruit=bruit8, h=h8, ep=ep8_eff, K="N" if K8 == "N" else K8n,
                    pas=lr8, mu=mu8, nes=nes8)
    apres8 = ("import numpy as np\nwith torch.no_grad():\n    _st = modele(X_test).numpy().ravel()\n"
              "RESULTAT = {'x': x, 'y': y, 'xt': x_test, 'st': _st, "
              "'ha': np.array(erreurs_app), 'ht': np.array(erreurs_test)}")
    r8 = executer(code8, apres8)
    with c_d:
        if r8["ok"]:
            R = r8["res"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=R["xt"], y=R["xt"] * 0 + np.cos(2 * R["xt"]) + R["xt"] * np.sin(3 * R["xt"])
                                     + np.sqrt(R["xt"]) - 2, name="f", line=dict(color="black", width=2)))
            fig.add_trace(go.Scatter(x=R["xt"], y=R["st"], name="réseau", line=dict(color=ROUGE, width=2)))
            fig.add_trace(go.Scatter(x=R["x"], y=R["y"], mode="markers", name="données d'apprentissage",
                                     marker=dict(color=BLEU, size=7)))
            fig.update_layout(height=360, xaxis_title="x", margin=dict(t=20), legend=dict(orientation="h", y=-0.2),
                              yaxis=dict(range=[-6, 6]))
            st.plotly_chart(fig, width="stretch", key="f8")
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=R["ha"], name="apprentissage", line=dict(color=BLEU)))
            fig.add_trace(go.Scatter(y=R["ht"], name="test", line=dict(color=ORANGE)))
            fig.update_layout(height=230, xaxis_title="époques", yaxis=dict(title="erreur quadratique", type="log"),
                              margin=dict(t=10), legend=dict(orientation="h", y=-0.35))
            st.plotly_chart(fig, width="stretch", key="f8b")
    with c_g:
        sortie_programme(r8)
    programme(code8, "apprentissage_1d", r8)
