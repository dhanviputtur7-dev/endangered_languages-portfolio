import html
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from openai import OpenAI
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Language Bridge", page_icon="🌍", layout="wide")

CHAT_MODEL = "duke-current"
EMBED_MODEL, EMBED_DIMS = "text-embedding-3-small", 256
MIN_SIM = 0.25  # matches below this cosine similarity are too weak to show
SAMPLE = None   # set to 500 to reproduce the I-9a sample; None uses every non-extinct language
DATA_URL = "https://drive.google.com/uc?export=download&id=1aJhMX-dsL1f-j8B9STFYuK8iFNEz34vx"
HERE = Path(__file__).parent
STATUS_COLOR = {"Vulnerable": "#2e7d32", "Definitely endangered": "#f9a825",
                "Severely endangered": "#ef6c00", "Critically endangered": "#c62828"}
CONF_COLOR = {"high": "#2e7d32", "medium": "#b8860b", "low": "#c62828"}

# ---------------------------------------------------------------- sidebar / key
with st.sidebar:
    st.header("⚙️ Settings")
    key = os.environ.get("LITELLM_TOKEN") or st.text_input(
        "Duke AI Gateway key (optional)", type="password",
        help="Leave blank to use demo mode. Kept only in this browser session, never saved.")
    status_filter = st.selectbox("Endangerment status", ["All", "Vulnerable", "Definitely endangered",
                                                         "Severely endangered", "Critically endangered"])
    show_trace = st.checkbox("Show agent steps (for reviewers)", value=True)
    st.divider()
    st.caption("Data: Endangered Languages Project"
               + (f" ({SAMPLE}-row sample). " if SAMPLE else " (all non-extinct languages). ")
               + "Purple boxes are AI estimates; verify them on Glottolog.")

st.title("🌍 Language Bridge")
st.write("Find **endangered languages** connected to a language you speak or a place you care about. "
         "Every result shows dataset facts plus an **AI estimate** you can check.")

DEMO = not key
if DEMO:
    st.caption("🧪 **Demo mode:** search and clustering run offline (keyword vectors). "
               "AI labels and explanations are placeholders until an AI Gateway key is added.")


@st.cache_resource
def get_client(k):
    return OpenAI(api_key=k, base_url="https://litellm.oit.duke.edu/v1")


client = None if DEMO else get_client(key)


def embed(texts):
    out = []
    for i in range(0, len(texts), 100):
        r = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100], dimensions=EMBED_DIMS)
        out.extend(d.embedding for d in sorted(r.data, key=lambda d: d.index))
    return np.asarray(out, dtype=float)


def ask_llm(prompt):
    return client.responses.create(model=CHAT_MODEL, input=prompt).output_text.strip()


# ---------------------------------------------------------------- data + ML (cached)
@st.cache_data
def load_languages():
    path = HERE / "endangered_languages.csv"
    if not path.exists():
        urllib.request.urlretrieve(DATA_URL, path)
    df = pd.read_csv(path).rename(columns={
        "Name in English": "name", "Countries": "countries", "ISO639-3 codes": "iso_codes",
        "Degree of endangerment": "status", "Description of the location": "location"})
    df = df[["ID", "name", "countries", "iso_codes", "status", "location"]]
    df = df.dropna(subset=["name", "location"])
    df = df[df["status"] != "Extinct"]
    df["countries"] = df["countries"].fillna("")
    df["iso_codes"] = df["iso_codes"].fillna("unknown")
    if SAMPLE:
        df = df.sample(SAMPLE, random_state=42)  # same sample as I-9a when SAMPLE = 500
    df = df.reset_index(drop=True)
    df["text"] = ("Language: " + df["name"] + ". Countries: " + df["countries"] +
                  ". Status: " + df["status"] + ". Location: " + df["location"])
    return df


@st.cache_resource(show_spinner="Preparing language vectors and clusters (first run only)…")
def build_index(_df, demo):
    vec_path = HERE / "language_vectors.npy"
    tfidf = svd = None
    if demo:  # offline: TF-IDF + SVD instead of AI embeddings
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        X = tfidf.fit_transform(_df["text"])
        svd = TruncatedSVD(n_components=100, random_state=42)
        vectors = svd.fit_transform(X) + 1e-9
    elif vec_path.exists() and np.load(vec_path).shape[0] == len(_df):
        vectors = np.load(vec_path)
    else:
        vectors = embed(_df["text"].tolist())
        np.save(vec_path, vectors)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    # K-Means: choose k by silhouette score (n_init=3 keeps this fast on the full dataset)
    scores = {k: silhouette_score(unit, KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(unit))
              for k in range(4, 15)}
    best_k = max(scores, key=scores.get)
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(unit)
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(unit)
    return unit, labels, xy, best_k, scores, pca.explained_variance_ratio_.sum(), tfidf, svd


languages = load_languages().copy()
try:
    unit_vectors, labels, xy, best_k, sil_scores, pca_var, tfidf, svd = build_index(languages, DEMO)
except Exception as ex:
    st.error(f"⚠️ Couldn't reach the AI Gateway to prepare the data ({type(ex).__name__}). "
             "Check your key and connection, then reload.")
    st.stop()
languages["cluster"], languages["pc1"], languages["pc2"] = labels, xy[:, 0], xy[:, 1]
N = len(languages)


def top_countries(s, n=2):
    c = s.str.split(",").explode().str.strip()
    return ", ".join(c[c != ""].value_counts().head(n).index)


cluster_names = languages.groupby("cluster")["countries"].apply(top_countries).to_dict()

# ---------------------------------------------------------------- agent steps
ROUTER_PROMPT = '''You route searches for an endangered-language discovery app.
Classify the user's request and reply with JSON only, no prose:
{"intent": "related_language" | "place" | "unclear" | "off_topic",
 "target": "<widely spoken language the user knows, or null>",
 "country": "<country/region named, in English, or null>",
 "clarify": "<one short question if intent is unclear, else null>"}
- related_language: user wants languages related to a language they know (e.g. "I speak Spanish").
- place: user names a place (travel, heritage, "my grandparents were from Sicily").
User request: '''

LABEL_PROMPT = ("You are labeling endangered languages. Using the language name, countries, ISO code, and location below, "
                "name the most closely related widely spoken language and the language family. Use your own knowledge of "
                "linguistics. If you are not sure, write 'unsure' and set confidence to low. Reply in exactly this format and "
                "nothing else: relative | family | confidence. Confidence must be high, medium, or low.")


LANG_COUNTRIES = {  # demo-mode lookup: widely spoken language -> countries where related languages are spoken
    "Spanish": ["Spain", "Mexico", "Guatemala", "Peru", "Bolivia", "Colombia", "Argentina", "Chile", "Ecuador"],
    "Italian": ["Italy", "Switzerland", "France"], "French": ["France", "Belgium", "Switzerland", "Canada"],
    "Portuguese": ["Brazil", "Portugal"], "English": ["United Kingdom", "Ireland", "United States", "Australia"],
    "German": ["Germany", "Austria", "Switzerland", "Italy"], "Russian": ["Russian Federation", "Ukraine", "Belarus"],
    "Hindi": ["India", "Nepal"], "Arabic": ["Morocco", "Algeria", "Egypt", "Oman", "Yemen"],
    "Mandarin": ["China"], "Chinese": ["China"], "Turkish": ["Turkey"], "Swahili": ["Kenya", "Tanzania"],
    "Japanese": ["Japan"], "Indonesian": ["Indonesia"], "Malay": ["Malaysia", "Indonesia"],
    "Tagalog": ["Philippines"], "Filipino": ["Philippines"],
}


def route_demo(user_text):
    t = user_text.lower()
    target = next((l for l in LANG_COUNTRIES if l.lower() in t), None)
    all_countries = sorted({c.strip() for cs in languages.countries for c in cs.split(",") if c.strip()}, key=len, reverse=True)
    country = next((c for c in all_countries if c.split(" (")[0].lower() in t), None)
    if target:
        return {"intent": "related_language", "target": target, "country": None, "clarify": None}
    if country:
        return {"intent": "place", "target": None, "country": country.split(" (")[0], "clarify": None}
    if len(t.split()) >= 2:  # no known language or country: still try a keyword search before asking
        return {"intent": "place", "target": None, "country": None, "clarify": None}
    return {"intent": "unclear", "target": None, "country": None,
            "clarify": "Could you name a language you speak (e.g. Spanish) or a country (e.g. Mexico)?"}


def route(user_text):
    if DEMO:
        return route_demo(user_text)
    raw = ask_llm(ROUTER_PROMPT + user_text)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        plan = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        plan = {}
    if plan.get("intent") not in {"related_language", "place", "unclear", "off_topic"}:
        plan = {"intent": "unclear", "target": None, "country": None,
                "clarify": "Could you name a language you speak or a place you're interested in?"}
    return plan


def query_vector(text):
    if DEMO:
        q = svd.transform(tfidf.transform([text]))[0]
    else:
        q = embed([text])[0]
    n = np.linalg.norm(q)
    return q / n if n else q


def retrieve(user_text, plan, k=5):
    if DEMO:  # keyword vectors match place words, so search with the countries behind the request
        search_text = " ".join([user_text, plan.get("country") or ""] + LANG_COUNTRIES.get(plan.get("target") or "", []))
    else:
        search_text = user_text
    q = query_vector(search_text)
    cand = languages.assign(similarity=unit_vectors @ q)
    countries = [plan["country"]] if plan.get("country") else LANG_COUNTRIES.get(plan.get("target") or "", []) if DEMO else []
    if status_filter != "All":
        cand = cand[cand.status == status_filter]
    if countries:
        pattern = "|".join(re.escape(c) for c in countries)
        in_country = cand[cand.countries.str.contains(pattern, case=False, na=False)]
        if len(in_country):
            cand = in_country
    cand = cand[cand.similarity >= (0.0 if DEMO and countries else 0.05 if DEMO else MIN_SIM)].sort_values("similarity", ascending=False)
    picked, per_cluster = [], {}
    for idx, r in cand.iterrows():  # K-Means diversity cap: max 2 per cluster
        if per_cluster.get(r.cluster, 0) < 2:
            picked.append(idx)
            per_cluster[r.cluster] = per_cluster.get(r.cluster, 0) + 1
        if len(picked) == k:
            break
    for idx in cand.index:  # if the cap left empty slots, fill them with the next-best matches
        if len(picked) == k:
            break
        if idx not in picked:
            picked.append(idx)
    return cand.loc[picked]


def parse_label(txt):
    p = [x.strip() for x in txt.split("|")]
    return p if len(p) == 3 else None


def label_and_check(row, target=None):
    if DEMO:
        return {"relative": "(AI off – demo)", "family": "(AI off – demo)", "confidence": "low",
                "flags": ["Demo mode: add an AI Gateway key to generate and cross-check this label"]}
    prompt = LABEL_PROMPT + (f"\n\nLanguage: {row['name']}\nCountries: {row['countries']}\n"
                             f"ISO code: {row['iso_codes']}\nLocation: {row['location']}")
    runs = []
    for _ in range(2):  # self-consistency: label twice
        try:
            runs.append(parse_label(ask_llm(prompt)))
        except Exception:
            runs.append(None)
    good = [r for r in runs if r]
    if not good:
        return {"relative": "unavailable", "family": "unavailable", "confidence": "low", "flags": ["AI label failed"]}
    rel, fam, conf = good[0]
    conf = conf.lower() if conf.lower() in CONF_COLOR else "low"
    flags = []
    if len(good) == 2 and (good[0][0].lower() != good[1][0].lower() or good[0][1].lower() != good[1][1].lower()):
        flags.append(f"Inconsistent between runs ({good[0][0]} vs {good[1][0]}); check Glottolog")
        conf = "low"
    if rel.lower() == "unsure":
        conf = "low"
        flags.append("Model was unsure")
    if rel.lower() in row["name"].lower():
        flags.append("Relative just repeats the language name")
        if conf == "high":
            conf = "medium"
    if target and rel.lower() != "unsure" and target.lower() not in (rel + fam).lower():
        flags.append(f"Not clearly related to {target}; shown as a regional match")
    return {"relative": rel, "family": fam, "confidence": conf, "flags": flags}


def explain(row, lab, user_text):
    if DEMO:
        return (f"{row['name']} is {row['status'].lower()} and spoken in {row['countries']}. "
                "It matched the place or language you mentioned, so it could be a good starting point to explore.")
    prompt = ("In 1-2 friendly sentences, tell this user how the endangered language below might connect to them. "
              "Use ONLY the facts given; say it is an estimate if confidence is low. No made-up facts.\n"
              f"User said: {user_text}\nLanguage: {row['name']} ({row['status']}), spoken in {row['countries']} "
              f"– {row['location']}.\nAI estimate: related to {lab['relative']}, family {lab['family']}, "
              f"confidence {lab['confidence']}.")
    try:
        return ask_llm(prompt)
    except Exception:
        return "Explanation unavailable right now. The dataset fields above are still accurate."


# ---------------------------------------------------------------- UI pieces
def card_html(r):
    e = lambda s: html.escape(str(s))
    iso = str(r["iso_codes"]).split(",")[0].strip()
    link = (f"https://glottolog.org/glottolog?iso={iso}" if iso != "unknown"
            else f"https://glottolog.org/glottolog?name={e(r['name'])}")
    flags = "".join(f"<li>⚠️ {e(f)}</li>" for f in r["flags"])
    loc = e(r["location"])[:180]
    return f"""
<div style="border:1px solid #ddd;border-radius:12px;padding:16px;margin:8px 0;background:white;color:#222">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <span style="font-size:19px;font-weight:700">{e(r['name'])}</span>
    <span style="background:{STATUS_COLOR.get(r['status'], '#777')};color:white;padding:3px 10px;border-radius:10px;font-size:12px">{e(r['status'])}</span>
  </div>
  <div style="color:#555;font-size:13px;margin:4px 0 8px">📍 {e(r['countries'])} – {loc}</div>
  <div style="background:#f5f3ff;border-left:4px solid #7c4dff;padding:8px 10px;font-size:14px;border-radius:4px">
    <div style="font-size:11px;color:#7c4dff;font-weight:700;letter-spacing:.5px">AI ESTIMATE · VERIFY BEFORE RELYING ON IT</div>
    Related to <b>{e(r['relative'])}</b> · Family <b>{e(r['family'])}</b> ·
    Confidence <b style="color:{CONF_COLOR[r['confidence']]}">{e(r['confidence'])}</b>
    <ul style="margin:4px 0 0;padding-left:18px;color:#8d6e00;font-size:13px">{flags}</ul>
  </div>
  <div style="margin-top:10px;font-size:14px"><b>How it connects to you:</b> {e(r['explanation'])}</div>
  <div style="font-size:12px;color:#666;margin-top:10px">
    🔎 Explore nearby: {e(', '.join(r['nearby']) or '—')} ·
    <a href="{link}" target="_blank">Check on Glottolog ↗</a> · match {r['similarity']:.2f}
  </div>
</div>"""


def map_figure(highlight_ids=()):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(languages.pc1, languages.pc2, c=languages.cluster, cmap="tab20", s=6, alpha=.3)
    sel = languages[languages.ID.isin(highlight_ids)]
    if len(sel):
        ax.scatter(sel.pc1, sel.pc2, c="#7c4dff", s=90, edgecolor="black", zorder=3)
        for _, r in sel.iterrows():
            ax.annotate(r["name"], (r.pc1, r.pc2), fontsize=8, xytext=(4, 4), textcoords="offset points")
    for c, g in languages.groupby("cluster"):
        ax.annotate(cluster_names[c].split(",")[0], (g.pc1.mean(), g.pc2.mean()), fontsize=7, color="#444")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Language map: K-Means clusters (PCA view)", fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main page
tab_search, tab_map = st.tabs(["🔍 Search", "🗺️ Language map (ML)"])

with tab_search:
    st.write("**Try:** *I speak Spanish* · *I'm travelling to Italy* · *my grandparents were from Nepal*")
    with st.form("search"):
        user_text = st.text_input("What language do you speak, or what place do you care about?",
                                  placeholder='e.g. "I speak Italian" or "travelling to Mexico"')
        submitted = st.form_submit_button("Find languages", type="primary")

    if submitted:
        if not user_text.strip():
            st.warning("✏️ Type a language you speak or a place you care about to get started.")
        else:
            try:
                with st.status("Running the agent…", expanded=show_trace) as status:
                    st.write("**1/5 Route:** figuring out what you're asking…")
                    plan = route(user_text)
                    st.json(plan)
                    if plan["intent"] in {"unclear", "off_topic"}:
                        status.update(label="Need a bit more detail", state="error")
                        st.session_state.result = {"state": "clarify", "plan": plan}
                    else:
                        st.write(f"**2/5 Retrieve:** embedding search over {N:,} records "
                                 + (f"(filtered to {plan['country']})" if plan.get("country") else "") + "…")
                        hits = retrieve(user_text, plan)
                        st.write(f"**3/5 Diversify:** kept {len(hits)} results, max 2 per K-Means cluster.")
                        results = []
                        for i, (_, row) in enumerate(hits.iterrows(), 1):
                            st.write(f"**4/5 Label + check** ({i}/{len(hits)}): {row['name']}")
                            lab = label_and_check(row, plan.get("target"))
                            st.write(f"**5/5 Explain:** {row['name']}")
                            nearby = languages[(languages.cluster == row.cluster) &
                                               (languages.ID != row.ID)].name.head(3).tolist()
                            results.append({**row.to_dict(), **lab,
                                            "explanation": explain(row, lab, user_text), "nearby": nearby})
                        state = "ok" if results else "no_results"
                        st.session_state.result = {"state": state, "plan": plan, "results": results}
                        status.update(label="Done ✅" if results else "No reliable matches",
                                      state="complete" if results else "error", expanded=False)
            except Exception as ex:
                st.error(f"⚠️ Something went wrong reaching the AI service ({type(ex).__name__}). "
                         "Check your key or connection and try again.")

    res = st.session_state.get("result")
    if res:
        if res["state"] == "clarify":
            st.info(f"🤔 {res['plan'].get('clarify') or 'Could you name a language you speak or a place?'}")
        elif res["state"] == "no_results":
            st.warning(f"😕 **No reliable matches.** None of the {N:,} languages here is close enough. "
                       "Try a broader place, another language, or set the status filter to All.")
        else:
            p = res["plan"]
            st.caption(f"Interpreted as **{p['intent'].replace('_', ' ')}**"
                       + (f" · language: **{p['target']}**" if p.get("target") else "")
                       + (f" · place: **{p['country']}**" if p.get("country") else ""))
            left, right = st.columns([3, 2])
            with left:
                for r in res["results"]:
                    st.markdown(card_html(r), unsafe_allow_html=True)
            with right:
                st.pyplot(map_figure([r["ID"] for r in res["results"]]))
                st.caption("Purple dots are your results. Nearby dots share wording and region, "
                           "not necessarily grammar.")

with tab_map:
    st.subheader("Traditional ML: K-Means + PCA")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Languages", f"{N:,}")
    c2.metric("Clusters (k)", best_k)
    c3.metric("Best silhouette", f"{sil_scores[best_k]:.3f}")
    c4.metric("PCA variance (2D)", f"{100 * pca_var:.1f}%")
    st.pyplot(map_figure())
    summary = languages.groupby("cluster").agg(
        size=("name", "size"),
        top_countries=("countries", lambda s: top_countries(s, 3)),
        pct_critical=("status", lambda s: round(100 * (s == "Critically endangered").mean(), 1)),
        examples=("name", lambda s: ", ".join(s.head(4))))
    st.dataframe(summary, use_container_width=True)
    st.line_chart(pd.Series(sil_scores, name="silhouette"), x_label="k", y_label="silhouette")
    st.caption("Clusters reflect region and wording, not language family. Low silhouette means soft "
               "boundaries, so they are used to browse and diversify results, not as labels.")