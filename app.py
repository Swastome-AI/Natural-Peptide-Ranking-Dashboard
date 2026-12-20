import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Natural Peptide Ranking Dashboard",
    page_icon="🧬",
    layout="wide"
)

st.title("Natural Peptide Ranking Dashboard")
st.markdown(
    "An interactive web tool for simulating gastrointestinal digestion, evaluating "
    "oral bioavailability, and screening the safety of natural peptides for **hair health**."
)

# -----------------------------------------------------------------------------
# Helper Functions (FollicPep Pipeline Logic)
# -----------------------------------------------------------------------------
AA_WEIGHTS = {
    'A': 89.09, 'R': 174.20, 'N': 132.12, 'D': 133.10, 'C': 121.15,
    'E': 147.13, 'Q': 146.15, 'G': 75.07, 'H': 155.16, 'I': 131.17,
    'L': 131.17, 'K': 146.19, 'M': 149.21, 'F': 165.19, 'P': 115.13,
    'S': 105.09, 'T': 119.12, 'W': 204.23, 'Y': 181.19, 'V': 117.15
}
WATER_MW = 18.015

def calc_mw(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(AA_WEIGHTS.get(aa, 110.0) for aa in seq) - WATER_MW * (len(seq) - 1)

def calc_net_charge(seq: str) -> int:
    pos = seq.count("K") + seq.count("R") + seq.count("H")
    neg = seq.count("D") + seq.count("E")
    return pos - neg

def calc_hydrophobic_ratio(seq: str) -> float:
    if not seq:
        return 0.0
    hydro = sum(seq.count(aa) for aa in "AILMFWV")
    return hydro / len(seq)

def cleave_peptide(seq: str, cut_residues: set, block_next: str = "P"):
    fragments = []
    start = 0
    for i in range(len(seq) - 1):
        if seq[i] in cut_residues and seq[i + 1] != block_next:
            fragments.append(seq[start:i + 1])
            start = i + 1
    fragments.append(seq[start:])
    return fragments

def simulate_gi_digestion(seq: str, use_pepsin=True, use_trypsin=True, use_chymotrypsin=True):
    frags = [seq]
    # Stomach: Pepsin (F, Y, W, L)
    if use_pepsin:
        new_frags = []
        for f in frags:
            new_frags.extend(cleave_peptide(f, set("FYWL"), block_next="P"))
        frags = new_frags
    # Small Intestine: Trypsin (K, R)
    if use_trypsin:
        new_frags = []
        for f in frags:
            new_frags.extend(cleave_peptide(f, set("KR"), block_next="P"))
        frags = new_frags
    # Small Intestine: Chymotrypsin (F, Y, W)
    if use_chymotrypsin:
        new_frags = []
        for f in frags:
            new_frags.extend(cleave_peptide(f, set("FYW"), block_next="P"))
        frags = new_frags

    intact_survival = (len(frags) == 1 and frags[0] == seq)
    absorbable_2_3 = [f for f in frags if 2 <= len(f) <= 3]
    return intact_survival, frags, absorbable_2_3

def compute_features(df: pd.DataFrame, use_pepsin: bool, use_trypsin: bool, use_chymotrypsin: bool) -> pd.DataFrame:
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).str.upper().str.strip()
    valid_aa = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
    df = df[df["sequence"].apply(lambda s: bool(valid_aa.match(s)))].reset_index(drop=True)

    df["length"] = df["sequence"].str.len()
    df["mw_da"] = df["sequence"].apply(calc_mw).round(1)
    df["net_charge"] = df["sequence"].apply(calc_net_charge)
    df["hydrophobic_pct"] = (df["sequence"].apply(calc_hydrophobic_ratio) * 100).round(1)
    df["proline_count"] = df["sequence"].apply(lambda s: s.count("P"))

    # Digestion simulation
    dig_results = df["sequence"].apply(
        lambda s: simulate_gi_digestion(s, use_pepsin, use_trypsin, use_chymotrypsin)
    )
    df["intact_survival"] = dig_results.apply(lambda r: r[0])
    df["fragments"] = dig_results.apply(lambda r: " | ".join(r[1]))
    df["absorbable_2_3aa_frags"] = dig_results.apply(lambda r: " | ".join(r[2]) if r[2] else "None")
    df["absorbable_count"] = dig_results.apply(lambda r: len(r[2]))

    # Heuristic safety flag (high positive charge + high hydrophobicity often correlates with hemolysis/toxicity)
    df["safety_flag"] = np.where(
        (df["net_charge"] >= 3) & (df["hydrophobic_pct"] >= 35),
        "High Risk (Cationic/Amphipathic)",
        "Low Risk"
    )
    return df

def calculate_score(df: pd.DataFrame, w_survival: float, w_absorb: float, w_safety: float) -> pd.DataFrame:
    df = df.copy()
    # Normalized component scores (0 to 1)
    s_survival = df["intact_survival"].astype(float)
    s_absorb = np.where((df["length"].between(2, 3)) | (df["absorbable_count"] > 0), 1.0, 0.0)
    s_safety = np.where(df["safety_flag"] == "Low Risk", 1.0, 0.0)

    total_w = w_survival + w_absorb + w_safety
    if total_w == 0:
        df["rank_score"] = 0.0
    else:
        df["rank_score"] = (
            (w_survival * s_survival + w_absorb * s_absorb + w_safety * s_safety) / total_w * 100
        ).round(1)
    return df.sort_values("rank_score", ascending=False)

# -----------------------------------------------------------------------------
# Sidebar Controls & File Upload
# -----------------------------------------------------------------------------
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader(
    "Upload Peptide CSV",
    type=["csv"],
    help="Expected columns: peptide_id, name, source_group, sequence, primary_relevance_activity"
)

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
else:
    st.sidebar.info("No file uploaded — attempting to load local `follicpep_starter_peptides.csv`.")
    try:
        raw_df = pd.read_csv("follicpep_starter_peptides.csv")
    except FileNotFoundError:
        st.warning("Please upload `follicpep_starter_peptides.csv` using the sidebar.")
        st.stop()

st.sidebar.header("2. GI Digestion Enzymes")
use_pepsin = st.sidebar.checkbox("Pepsin (Stomach: F, Y, W, L)", value=True)
use_trypsin = st.sidebar.checkbox("Trypsin (Intestine: K, R)", value=True)
use_chymotrypsin = st.sidebar.checkbox("Chymotrypsin (Intestine: F, Y, W)", value=True)

st.sidebar.header("3. Ranking Weights")
w_survival = st.sidebar.slider("Intact GI Survival Weight", 0.0, 5.0, 2.0, 0.5)
w_absorb = st.sidebar.slider("Oral Absorbability (2-3 aa) Weight", 0.0, 5.0, 2.0, 0.5)
w_safety = st.sidebar.slider("Safety (Low Hemolysis Risk) Weight", 0.0, 5.0, 3.0, 0.5)

# Run Pipeline
df_processed = compute_features(raw_df, use_pepsin, use_trypsin, use_chymotrypsin)
df_ranked = calculate_score(df_processed, w_survival, w_absorb, w_safety)

# Source Group Filter
if "source_group" in df_ranked.columns:
    groups = ["All"] + sorted(df_ranked["source_group"].dropna().unique().tolist())
    selected_group = st.sidebar.selectbox("Filter by Source Group", groups)
    if selected_group != "All":
        df_view = df_ranked[df_ranked["source_group"] == selected_group]
    else:
        df_view = df_ranked
else:
    df_view = df_ranked

# -----------------------------------------------------------------------------
# Main Dashboard Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview & Visuals",
    "🧪 In Silico Digestion",
    "🏆 Ranked Candidates",
    "🔬 Single-Sequence Analyzer"
])

# --- TAB 1: Overview & Visuals ---
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Unique Peptides", len(df_view))
    c2.metric("Intact GI Survival", f"{df_view['intact_survival'].mean() * 100:.1f}%")
    c3.metric("Yields 2–3 aa Fragments", f"{(df_view['absorbable_count'] > 0).mean() * 100:.1f}%")
    c4.metric("Low Safety Risk", f"{(df_view['safety_flag'] == 'Low Risk').mean() * 100:.1f}%")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Peptide Length Distribution")
        fig1, ax1 = plt.subplots(figsize=(6, 3.5))
        ax1.hist(df_view["length"], bins=range(1, int(df_view["length"].max()) + 3), color="#2b8cbe", edgecolor="white")
        ax1.axvspan(2, 3.99, color="#a6bddb", alpha=0.4, label="Optimal Oral Window (2–3 aa)")
        ax1.set_xlabel("Sequence Length (Amino Acids)")
        ax1.set_ylabel("Count")
        ax1.set_title("Peptide Lengths vs. Optimal PepT1 Window")
        ax1.legend()
        st.pyplot(fig1)

    with col_right:
        st.subheader("Net Charge vs. Hydrophobicity (Safety Map)")
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        colors = df_view["safety_flag"].map({"Low Risk": "#2ca25f", "High Risk (Cationic/Amphipathic)": "#de2d26"})
        ax2.scatter(df_view["hydrophobic_pct"], df_view["net_charge"], c=colors, s=80, alpha=0.8, edgecolors="black")
        ax2.axhline(3, color="#de2d26", linestyle="--", alpha=0.5, label="Charge ≥ +3 Risk Line")
        ax2.axvline(35, color="#de2d26", linestyle=":", alpha=0.5, label="Hydrophobic ≥ 35% Risk Line")
        ax2.set_xlabel("Hydrophobic Residues (%)")
        ax2.set_ylabel("Net Charge")
        ax2.set_title("Hemolysis / Toxicity Heuristic Screen")
        ax2.legend()
        st.pyplot(fig2)

# --- TAB 2: In Silico Digestion ---
with tab2:
    st.subheader("Simulated GI Digestion Results")
    st.write("Proline (`P`) immediately following a cleavage site blocks enzymatic cutting.")
    dig_cols = [
        col for col in [
            "peptide_id", "name", "source_group", "sequence",
            "length", "intact_survival", "fragments", "absorbable_2_3aa_frags"
        ] if col in df_view.columns
    ]
    st.dataframe(df_view[dig_cols], use_container_width=True)

# --- TAB 3: Ranked Candidates ---
with tab3:
    st.subheader("Multi-Objective Ranked Candidates")
    rank_cols = [
        col for col in [
            "peptide_id", "name", "source_group", "sequence", "mw_da",
            "net_charge", "hydrophobic_pct", "intact_survival",
            "safety_flag", "rank_score", "primary_relevance_activity"
        ] if col in df_view.columns
    ]
    st.dataframe(df_view[rank_cols], use_container_width=True)

    csv_export = df_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Ranked Results as CSV",
        data=csv_export,
        file_name="ranked_peptides_results.csv",
        mime="text/csv"
    )

# --- TAB 4: Single-Sequence Analyzer ---
with tab4:
    st.subheader("Test a New Peptide Sequence")
    user_seq = st.text_input("Enter amino acid sequence (e.g., GPH, KLYWPRVG, VPP):", value="GPH").upper().strip()

    if user_seq:
        if not re.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$", user_seq):
            st.error("Please enter only the 20 standard amino acid letters (A-Y, excluding B, J, O, U, X, Z).")
        else:
            intact, frags, abs_frags = simulate_gi_digestion(user_seq, use_pepsin, use_trypsin, use_chymotrypsin)
            mw = calc_mw(user_seq)
            chg = calc_net_charge(user_seq)
            hyd = calc_hydrophobic_ratio(user_seq) * 100

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Length", f"{len(user_seq)} aa")
            m2.metric("Mol. Weight", f"{mw:.1f} Da")
            m3.metric("Net Charge", chg)
            m4.metric("Hydrophobic %", f"{hyd:.1f}%")

            st.write("**Intact Survival:**", "Yes (Resists selected enzymes)" if intact else "No (Cleaved)")
            st.write("**All Resulting Fragments:**", " → ".join(frags))
            st.write("**Absorbable 2–3 aa Fragments:**", ", ".join(abs_frags) if abs_frags else "None")
            if chg >= 3 and hyd >= 35:
                st.warning("Safety Flag: High cationic charge and hydrophobicity — screen carefully for hemolysis/cytotoxicity.")
            else:
                st.success("Safety Flag: Low heuristic risk (still requires formal ML & experimental validation).")
