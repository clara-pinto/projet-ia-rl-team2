"""
Coach RL – Interface de simulation de course
=============================================
Lancez avec :  streamlit run app.py
"""

import time
import random
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ─────────────────────────────────────────────────────────────────────────────
# 1. DONNÉES MÉTIER  (reprises du notebook)
# ─────────────────────────────────────────────────────────────────────────────

PROFILS = {
    ("F", 0): {"label": "Femme – endurance faible",   "fc_seuil": 170, "vitesse_base": 2.0, "cout_seuil": 1.8},
    ("F", 1): {"label": "Femme – endurance moyenne",  "fc_seuil": 165, "vitesse_base": 2.4, "cout_seuil": 1.6},
    ("F", 2): {"label": "Femme – endurance élevée",   "fc_seuil": 160, "vitesse_base": 2.8, "cout_seuil": 1.4},
    ("M", 0): {"label": "Homme – endurance faible",   "fc_seuil": 175, "vitesse_base": 2.3, "cout_seuil": 1.8},
    ("M", 1): {"label": "Homme – endurance moyenne",  "fc_seuil": 170, "vitesse_base": 2.8, "cout_seuil": 1.6},
    ("M", 2): {"label": "Homme – endurance élevée",   "fc_seuil": 165, "vitesse_base": 3.3, "cout_seuil": 1.4},
}

DELTA_VITESSE = 0.3
VITESSE_MIN   = 1.0
VITESSE_MAX   = 6.0
DIST_KM_SEG   = 1_000  # 1 km par segment (en mètres)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ASSIGNATION DE PROFIL  (règles heuristiques reprises des clusters)
# ─────────────────────────────────────────────────────────────────────────────

def assigner_profil(genre: str, fc_repos: int, fc_max: int, vitesse_souhaitee: float) -> tuple:
    """
    Affecte un niveau d'endurance (0/1/2) à partir des données physiologiques.
    Logique : ratio FC cible / vitesse ≈ 'coût cardiaque' par m/s
              • ratio bas  → endurant  (niveau 2)
              • ratio haut → débutant  (niveau 0)
    Les seuils sont calés sur les percentiles observés dans le dataset Strava.
    """
    fc_cible = fc_repos + 0.75 * (fc_max - fc_repos)   # zone d'effort modéré
    ratio    = fc_cible / max(vitesse_souhaitee, 0.5)

    if ratio < 55:
        niveau = 2   # endurant
    elif ratio < 70:
        niveau = 1   # moyen
    else:
        niveau = 0   # débutant

    return (genre, niveau)


# ─────────────────────────────────────────────────────────────────────────────
# 3. SIMULATION / ENVIRONNEMENT  (repris du notebook – CourseEnv)
# ─────────────────────────────────────────────────────────────────────────────

N_BINS    = [5, 5, 5, 5, 4, 2, 3]
N_ACTIONS = 3

def discretiser(state: np.ndarray) -> tuple:
    bornes = [
        np.linspace(0, 1, N_BINS[0] + 1),
        np.linspace(0, 1, N_BINS[1] + 1),
        np.linspace(0, 1, N_BINS[2] + 1),
        np.linspace(0, 2, N_BINS[3] + 1),
        np.linspace(0, 1, N_BINS[4] + 1),
        np.array([0, 0.5, 1.5]),
        np.linspace(0, 1, N_BINS[6] + 1),
    ]
    return tuple(
        int(np.clip(np.digitize(state[i], bornes[i]) - 1, 0, N_BINS[i] - 1))
        for i in range(len(N_BINS))
    )


class CourseEnv:
    def __init__(self, genre: str, niveau: int, distance_totale: float,
                 fc_repos: int, fc_max: int, cout_seuil_override: float | None = None):
        self.genre           = genre
        self.niveau          = niveau
        self.profil          = PROFILS[(genre, niveau)].copy()
        self.distance_totale = distance_totale
        self.fc_repos        = fc_repos
        self.fc_max          = fc_max
        if cout_seuil_override is not None:
            self.profil["cout_seuil"] = cout_seuil_override
        self.reset()

    def reset(self):
        self.dist_parcourue = 0.0
        self.vitesse        = self.profil["vitesse_base"]
        self.fc             = float(self.fc_repos + 0.6 * (self.fc_max - self.fc_repos))
        self.cout_cum       = 0.0
        self.epuise         = False
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        dist_restante = max(0, self.distance_totale - self.dist_parcourue)
        cout_norm     = self.cout_cum / self.profil["cout_seuil"]
        genre_bin     = 1 if self.genre == "M" else 0
        return np.array([
            self.dist_parcourue / self.distance_totale,
            dist_restante       / self.distance_totale,
            self.fc             / 220,
            cout_norm,
            self.vitesse        / VITESSE_MAX,
            genre_bin,
            self.niveau / 2,
        ], dtype=np.float32)

    def step(self, action: int):
        if action == 0:
            self.vitesse = max(VITESSE_MIN, self.vitesse - DELTA_VITESSE)
        elif action == 2:
            self.vitesse = min(VITESSE_MAX, self.vitesse + DELTA_VITESSE)

        # Segment = 1 km (ou tronçon restant si inférieur à 1 km)
        dist_restante_avant = max(0.0, self.distance_totale - self.dist_parcourue)
        dist_seg            = min(DIST_KM_SEG, dist_restante_avant)
        self.dist_parcourue += dist_seg

        # Temps écoulé sur ce kilomètre (s) = distance / vitesse
        temps_seg = dist_seg / self.vitesse if self.vitesse > 0 else 0.0

        bruit_fc  = np.random.normal(0, 1)
        # FC : variation proportionnelle au temps (sur 1 km), ≈ même amplitude que l'ancien pas/60 s
        delta_fc  = (action - 1) * 4 * (temps_seg / 60.0) + bruit_fc
        self.fc   = float(np.clip(self.fc + delta_fc, 60, 220))

        # Coût énergétique proportionnel à la distance parcourue (1 km)
        cout_seg       = (self.vitesse ** 2) * dist_seg / (1_000_000 * self.profil["cout_seuil"])
        self.cout_cum += cout_seg

        if self.fc > 200 and self.cout_cum > self.profil["cout_seuil"] * 1.5:
            self.epuise = True

        reward = dist_seg / 100
        if self.fc > self.profil["fc_seuil"]:
            reward -= 10
        if self.cout_cum > self.profil["cout_seuil"]:
            reward -= 10
        if self.vitesse < VITESSE_MIN + 0.2:
            reward -= 5
        if self.epuise:
            reward -= 50

        done = self.dist_parcourue >= self.distance_totale or self.epuise
        if self.dist_parcourue >= self.distance_totale:
            reward += 200

        return self._get_state(), reward, done


# ─────────────────────────────────────────────────────────────────────────────
# 4. ENTRAÎNEMENT Q-LEARNING  (mis en cache pour ne tourner qu'une fois)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Entraînement de l'agent RL en cours…")
def get_q_tables() -> dict:
    """Entraîne un agent Q-Learning pour chaque profil et met les Q-tables en cache."""
    agents = {}
    for genre in ("F", "M"):
        for niveau in (0, 1, 2):
            q_table = np.zeros(N_BINS + [N_ACTIONS])
            env     = CourseEnv(genre=genre, niveau=niveau,
                                distance_totale=10_000, fc_repos=55, fc_max=190)
            epsilon = 1.0
            alpha   = 0.1
            gamma   = 0.95
            decay   = (1.0 - 0.05) / 3000

            for _ in range(3000):
                state = env.reset()
                s     = discretiser(state)
                done  = False
                while not done:
                    if random.random() < epsilon:
                        action = random.randint(0, 2)
                    else:
                        action = int(np.argmax(q_table[s]))
                    next_state, reward, done = env.step(action)
                    s_next   = discretiser(next_state)
                    best_q   = np.max(q_table[s_next])
                    q_table[s][action] += alpha * (reward + gamma * best_q - q_table[s][action])
                    s = s_next
                epsilon = max(0.05, epsilon - decay)

            agents[(genre, niveau)] = q_table

    return agents


# ─────────────────────────────────────────────────────────────────────────────
# 5. GÉNÉRATION DU TABLEAU D'OPTIMISATION  (plan de course complet)
# ─────────────────────────────────────────────────────────────────────────────

ACTION_LABEL = {0: "🐢 Ralentir", 1: "➡️ Maintenir", 2: "🚀 Accélérer"}

def generer_plan(genre: str, niveau: int, distance_totale: float,
                 fc_repos: int, fc_max: int, cout_seuil_override: float | None,
                 q_tables: dict) -> list[dict]:
    """Rejoue une course complète avec l'agent entraîné et retourne chaque segment."""
    q_table = q_tables[(genre, niveau)]
    env     = CourseEnv(genre, niveau, distance_totale, fc_repos, fc_max, cout_seuil_override)
    state   = env.reset()
    profil  = env.profil

    segments = []
    done     = False
    t        = 0

    while not done:
        s      = discretiser(state)
        action = int(np.argmax(q_table[s]))
        next_state, reward, done = env.step(action)
        t += 1

        dist_p     = min(env.dist_parcourue, distance_totale)
        dist_r     = max(0.0, distance_totale - dist_p)
        cout_pct   = env.cout_cum / profil["cout_seuil"] * 100
        fc_seuil   = profil["fc_seuil"]
        alerte     = ""
        if env.epuise:
            alerte = "🔴 ÉPUISEMENT"
        elif cout_pct > 90:
            alerte = "🟠 Énergie critique"
        elif env.fc > fc_seuil:
            alerte = "🟡 FC > seuil"
        elif dist_r < distance_totale * 0.1 and not done:
            alerte = "🏁 Dernière ligne droite"

        # Allure en min/km
        allure_minkm = (1000 / env.vitesse / 60) if env.vitesse > 0 else 99

        # Temps mis sur ce km : c'est l'allure même (1 000 m / vitesse)
        # Le dernier segment peut faire moins de 1 km, mais l'allure reste la même
        temps_km_s  = 1000.0 / env.vitesse if env.vitesse > 0 else 0.0
        temps_km_m  = int(temps_km_s // 60)
        temps_km_s2 = int(temps_km_s % 60)

        segments.append({
            "Km":               t,
            "Dist. parcourue":  f"{dist_p:,.0f} m",
            "Dist. restante":   f"{dist_r:,.0f} m",
            "Temps / km":       f"{temps_km_m}:{temps_km_s2:02d}",
            "Allure":           f"{int(allure_minkm)}:{int((allure_minkm % 1)*60):02d} /km",
            "Consigne":         ACTION_LABEL[action],
            "FC estimée":       f"{env.fc:.0f} bpm",
            "Énergie cumulée":  f"{cout_pct:.0f} %",
            "Alerte":           alerte,
            # raw values for simulation
            "_vitesse":  env.vitesse,
            "_fc":       env.fc,
            "_cout_pct": cout_pct,
            "_dist_p":   dist_p,
            "_action":   action,
            "_reward":   reward,
            "_done":     done,
        })
        state = next_state

    return segments


# ─────────────────────────────────────────────────────────────────────────────
# 6. GRAPHIQUES
# ─────────────────────────────────────────────────────────────────────────────

def build_charts(segments: list[dict], profil: dict, current_idx: int):
    """Renvoie une figure matplotlib avec 3 sous-graphiques pour les segments joués."""
    shown = segments[: current_idx + 1]
    kms      = [s["Km"]        for s in shown]
    vitesses = [s["_vitesse"]  for s in shown]
    fcs      = [s["_fc"]       for s in shown]
    dist_ps  = [s["_dist_p"]   for s in shown]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    fig.patch.set_facecolor("#0e1117")
    for ax in axes:
        ax.set_facecolor("#1a1d23")
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")
        ax.xaxis.label.set_color("white")
        ax.title.set_color("white")
        for sp in ax.spines.values():
            sp.set_color("#444")

    axes[0].plot(kms, vitesses, color="#4fa3e0", linewidth=2)
    axes[0].axhline(VITESSE_MIN, color="#f0a500", linestyle="--", linewidth=1, label="Vitesse min")
    axes[0].set(title="Vitesse (m/s)", xlabel="Km", ylabel="m/s")
    axes[0].legend(facecolor="#1a1d23", labelcolor="white", fontsize=8)
    axes[0].grid(True, alpha=0.2)

    axes[1].plot(kms, fcs, color="#e05454", linewidth=2)
    axes[1].axhline(profil["fc_seuil"], color="#ff4444", linestyle="--", linewidth=1, label="Seuil FC")
    axes[1].set(title="Fréquence cardiaque (bpm)", xlabel="Km", ylabel="bpm")
    axes[1].legend(facecolor="#1a1d23", labelcolor="white", fontsize=8)
    axes[1].grid(True, alpha=0.2)

    total = segments[-1]["_dist_p"]
    axes[2].plot(kms, dist_ps, color="#4fc97e", linewidth=2)
    axes[2].axhline(total, color="#44ff88", linestyle="--", linewidth=1, label="Objectif")
    axes[2].set(title="Distance parcourue (m)", xlabel="Km", ylabel="m")
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes[2].legend(facecolor="#1a1d23", labelcolor="white", fontsize=8)
    axes[2].grid(True, alpha=0.2)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. INTERFACE STREAMLIT
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="🏃 Coach RL – Simulation de course",
    page_icon="🏃",
    layout="wide",
)

st.title("🏃 Coach RL – Préparez et simulez votre course")
st.caption("Interface interactive basée sur l'apprentissage par renforcement (Q-Learning)")

# ── Chargement Q-tables (mis en cache) ──────────────────────────────────────
q_tables = get_q_tables()

# ── Initialisation session_state ────────────────────────────────────────────
for key, default in {
    "sim_running":   False,
    "sim_paused":    False,
    "sim_idx":       -1,
    "segments":      [],
    "profil_key":    None,
    "plan_generated": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE GAUCHE : formulaire
# ─────────────────────────────────────────────────────────────────────────────
col_form, col_main = st.columns([1, 2.6], gap="large")

with col_form:
    st.subheader("📋 Profil coureur")

    genre_input = st.selectbox("Genre", ["Homme (M)", "Femme (F)"], index=0)
    genre = "M" if genre_input.startswith("Homme") else "F"

    fc_repos = st.slider("FC repos (bpm)", 40, 90, 60)
    fc_max   = st.slider("FC max (bpm)",   150, 220, 190)
    fc_cible = int(fc_repos + 0.75 * (fc_max - fc_repos))
    st.info(f"FC cible effort modéré : **{fc_cible} bpm**")

    distance_km   = st.slider("Distance de course (km)", 1.0, 42.0, 10.0, step=0.5)
    distance_m    = distance_km * 1000

    vitesse_souh  = st.slider("Allure souhaitée (m/s)", 1.5, 5.5, 2.8, step=0.1)
    allure_minkm  = 1000 / vitesse_souh / 60
    st.caption(f"≈ {int(allure_minkm)}:{int((allure_minkm % 1)*60):02d} min/km")

    cout_seuil_in = st.slider("Seuil fatigue / coût cardio max", 1.0, 3.0, 1.6, step=0.1,
                               help="Plus la valeur est basse, plus l'agent sera prudent sur l'énergie dépensée")

    st.markdown("---")

    # ── Assignation de profil ─────────────────────────────────────────────
    profil_key = assigner_profil(genre, fc_repos, fc_max, vitesse_souh)
    profil     = PROFILS[profil_key]

    st.subheader("🎯 Profil attribué")
    niveau_labels = ["Faible", "Moyen", "Élevé"]
    couleurs       = ["🔴", "🟡", "🟢"]
    niv            = profil_key[1]

    st.markdown(f"""
    | Paramètre | Valeur |
    |---|---|
    | **Profil** | {profil['label']} |
    | **Niveau endurance** | {couleurs[niv]} {niveau_labels[niv]} |
    | **Seuil FC** | {profil['fc_seuil']} bpm |
    | **Vitesse de base** | {profil['vitesse_base']} m/s |
    | **Seuil énergie** | {cout_seuil_in:.1f} (personnalisé) |
    """)

    st.markdown("---")

    btn_plan = st.button("📊 Générer le plan de course", use_container_width=True, type="primary")

# ─────────────────────────────────────────────────────────────────────────────
# LOGIQUE : génération du plan
# ─────────────────────────────────────────────────────────────────────────────
if btn_plan:
    with st.spinner("Calcul du plan optimal…"):
        segs = generer_plan(
            genre=profil_key[0], niveau=profil_key[1],
            distance_totale=distance_m,
            fc_repos=fc_repos, fc_max=fc_max,
            cout_seuil_override=cout_seuil_in,
            q_tables=q_tables,
        )
    st.session_state["segments"]       = segs
    st.session_state["profil_key"]     = profil_key
    st.session_state["plan_generated"] = True
    st.session_state["sim_running"]    = False
    st.session_state["sim_paused"]     = False
    st.session_state["sim_idx"]        = -1

# ─────────────────────────────────────────────────────────────────────────────
# COLONNE DROITE : tableau + simulation
# ─────────────────────────────────────────────────────────────────────────────
with col_main:

    if not st.session_state["plan_generated"]:
        st.info("👈 Renseignez votre profil et cliquez sur **Générer le plan de course** pour commencer.")

    else:
        segments   = st.session_state["segments"]
        pk         = st.session_state["profil_key"]
        p          = PROFILS[pk]
        n_seg      = len(segments)
        sim_idx    = st.session_state["sim_idx"]

        # ── Tableau d'optimisation ─────────────────────────────────────────
        st.subheader("📋 Plan d'optimisation segment par segment")

        display_cols = ["Km", "Dist. parcourue", "Dist. restante",
                        "Temps / km", "Allure", "Consigne",
                        "FC estimée", "Énergie cumulée", "Alerte"]
        df_plan = pd.DataFrame(segments)[display_cols]

        def style_row(row):
            alerte = row["Alerte"]
            if "ÉPUISEMENT" in alerte:
                return ["background-color: #4a0000; color: white"] * len(row)
            if "critique" in alerte:
                return ["background-color: #3a2500; color: white"] * len(row)
            if "FC > seuil" in alerte:
                return ["background-color: #2a2000; color: white"] * len(row)
            return [""] * len(row)

        # Mise en surbrillance du segment actif
        def style_active(row):
            base  = style_row(row)
            idx   = row.name
            if idx == sim_idx:
                return ["background-color: #1a3a5c; font-weight: bold; color: white"] * len(row)
            return base

        st.dataframe(
            df_plan.style.apply(style_active, axis=1),
            use_container_width=True,
            height=320,
        )

        # ── Boutons de simulation ──────────────────────────────────────────
        st.subheader("▶️ Simulation en direct")
        b1, b2, b3 = st.columns(3)

        with b1:
            if st.button("▶ Start", use_container_width=True, type="primary",
                         disabled=st.session_state["sim_running"]):
                st.session_state["sim_running"] = True
                st.session_state["sim_paused"]  = False
                if st.session_state["sim_idx"] < 0:
                    st.session_state["sim_idx"] = 0
                st.rerun()

        with b2:
            lbl_pause = "⏸ Pause" if not st.session_state["sim_paused"] else "▶ Reprendre"
            if st.button(lbl_pause, use_container_width=True,
                         disabled=not st.session_state["sim_running"]):
                st.session_state["sim_paused"] = not st.session_state["sim_paused"]
                st.rerun()

        with b3:
            if st.button("⏹ Reset", use_container_width=True):
                st.session_state["sim_running"] = False
                st.session_state["sim_paused"]  = False
                st.session_state["sim_idx"]     = -1
                st.rerun()

        # ── Jauge de progression ───────────────────────────────────────────
        sim_idx = st.session_state["sim_idx"]
        if sim_idx >= 0:
            seg_cur  = segments[sim_idx]
            progress = min(1.0, seg_cur["_dist_p"] / distance_m)
            st.progress(progress, text=f"Progression : {seg_cur['_dist_p']:,.0f} m / {distance_m:,.0f} m")

        # ── Métriques temps réel ───────────────────────────────────────────
        if sim_idx >= 0:
            cur = segments[sim_idx]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Allure actuelle",    cur["Allure"])
            m2.metric("FC estimée",         cur["FC estimée"])
            m3.metric("Énergie cumulée",    cur["Énergie cumulée"])
            m4.metric("Consigne coach",     cur["Consigne"])

            if cur["Alerte"]:
                if "ÉPUISEMENT" in cur["Alerte"]:
                    st.error(f"⚠️ {cur['Alerte']} — Course arrêtée !")
                elif "critique" in cur["Alerte"]:
                    st.warning(f"⚠️ {cur['Alerte']}")
                else:
                    st.info(cur["Alerte"])

        # ── Graphiques dynamiques ──────────────────────────────────────────
        chart_placeholder = st.empty()
        if sim_idx >= 0:
            fig = build_charts(segments, p, sim_idx)
            chart_placeholder.pyplot(fig)
            plt.close(fig)

        # ── Bilan final ────────────────────────────────────────────────────
        bilan_placeholder = st.empty()
        sim_fini = sim_idx >= n_seg - 1 and sim_idx >= 0

        if sim_fini:
            last    = segments[-1]
            arrivee = last["_dist_p"] >= distance_m * 0.99
            total_r = sum(s["_reward"] for s in segments)
            # Durée totale = somme (1 km / vitesse) pour tous les segments sauf le dernier
            # + (distance réelle dernier segment / vitesse) pour le dernier tronçon
            duree_s = sum(
                (DIST_KM_SEG / s["_vitesse"]) if s["_vitesse"] > 0 else 0.0
                for s in segments[:-1]
            )
            last_dist = last["_dist_p"] - (segments[-2]["_dist_p"] if len(segments) > 1 else 0.0)
            if last["_vitesse"] > 0:
                duree_s += last_dist / last["_vitesse"]
            duree_m   = int(duree_s // 60)
            duree_s_r = int(duree_s % 60)

            with bilan_placeholder.container():
                st.markdown("---")
                st.subheader("🏆 Bilan de course")
                if arrivee:
                    st.success("✅ Arrivée ! Bravo, vous avez terminé la course !")
                else:
                    st.error("❌ Course interrompue par épuisement.")

                ba, bb, bc, bd = st.columns(4)
                ba.metric("Distance parcourue", f"{last['_dist_p']:,.0f} m")
                bb.metric("Durée totale",        f"{duree_m} min {duree_s_r:02d} s")
                bc.metric("Récompense totale RL", f"{total_r:.0f} pts")
                vitesse_moy = last["_dist_p"] / duree_s if duree_s > 0 else 0
                allure_moy  = 1000 / vitesse_moy / 60 if vitesse_moy > 0 else 0
                bd.metric("Allure moyenne", f"{int(allure_moy)}:{int((allure_moy % 1)*60):02d} /km")

                nb_alertes = sum(1 for s in segments if s["Alerte"])
                col_s1, col_s2 = st.columns(2)
                col_s1.metric("Km avec alerte", f"{nb_alertes} / {n_seg}")
                col_s2.metric("FC max atteinte", f"{max(s['_fc'] for s in segments):.0f} bpm")

        # ─────────────────────────────────────────────────────────────────
        # BOUCLE DE SIMULATION (avance automatiquement)
        # ─────────────────────────────────────────────────────────────────
        if st.session_state["sim_running"] and not st.session_state["sim_paused"]:
            current = st.session_state["sim_idx"]
            if current < n_seg - 1:
                time.sleep(0.6)
                st.session_state["sim_idx"] += 1
                # Arrêt auto si épuisement
                if segments[st.session_state["sim_idx"]]["_done"]:
                    st.session_state["sim_running"] = False
                st.rerun()
            else:
                st.session_state["sim_running"] = False
                st.rerun()
