import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from experiment import DEFAULTS,FUNCTIONS,SEEDS,BOUNDS,run_experiment

st.set_page_config(page_title="Evolution Lab",page_icon="🧬",layout="wide")
st.markdown('''<style>
.stApp {background-color:#FBFAFD;background-image:radial-gradient(#ded9e7 0.65px,transparent 0.65px);background-size:18px 18px;}
[data-testid="stSidebar"] {background:#F0EDF6;}
.block-container {padding-top:2.4rem;max-width:1450px;}
[data-testid="stMetric"] {background:white;border:1px solid #E4DEEE;border-radius:14px;padding:16px;}
[data-testid="stMetricLabel"] {color:#65577F;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;border-radius:14px;}
.stButton button {border-radius:9px;font-weight:650;}
</style>''',unsafe_allow_html=True)

COLORS = {"GA":"#79639D","MA":"#448D80"}
FILLS = {"GA":"rgba(121,99,157,.15)","MA":"rgba(68,141,128,.15)"}
FLOOR = 1e-12


def curve(fig,x,values,alg):
    q1,med,q3 = np.percentile(values,[25,50,75],axis=0)
    fig.add_scatter(x=x,y=np.maximum(q1,FLOOR),mode="lines",line=dict(width=0,shape="hv"),showlegend=False,hoverinfo="skip")
    fig.add_scatter(x=x,y=np.maximum(q3,FLOOR),mode="lines",line=dict(width=0,shape="hv"),fill="tonexty",fillcolor=FILLS[alg],showlegend=False,hoverinfo="skip")
    fig.add_scatter(x=x,y=np.maximum(med,FLOOR),customdata=med,name=alg,mode="lines+markers" if len(x)==1 else "lines",
                    line=dict(color=COLORS[alg],width=3,shape="hv"),hovertemplate="%{x}<br>Median fitness: %{customdata:.6g}<extra>%{fullData.name}</extra>")


def chart(fig,xlabel,height=350):
    fig.update_layout(height=height,template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",
                      font=dict(color="#302941",family="Arial"),margin=dict(l=12,r=15,t=20,b=10),legend=dict(orientation="h",y=1.12),
                      xaxis_title=xlabel,yaxis_title="Best fitness (log scale)",yaxis_type="log")
    fig.update_xaxes(gridcolor="#EFEAF5");fig.update_yaxes(gridcolor="#EFEAF5")
    return fig


def comparison(rows):
    data = []
    for alg in dict.fromkeys(r["algorithm"] for r in rows):
        runs = [r for r in rows if r["algorithm"]==alg]
        v = [r["best_fitness"] for r in runs];best = min(runs,key=lambda r:r["best_fitness"])
        data.append({"Algorithm":alg,"Best fitness":min(v),"Median fitness":np.median(v),"Mean fitness":np.mean(v),
                     "Sample std":np.std(v,ddof=1) if len(v)>1 else None,"Median time (s)":np.median([r["execution_time"] for r in runs]),
                     "Median evaluations":np.median([r["evaluations"] for r in runs]),"Median generations":np.median([r["generations"] for r in runs]),
                     "Best solution":str([round(x,8) for x in best["best_individual"]])})
    return pd.DataFrame(data)


with st.sidebar:
    st.caption("AI310 / CS361  ·  PROJECT 27")
    st.header("Experiment setup")
    name = st.selectbox("Benchmark function",list(FUNCTIONS)+["all six"],format_func=lambda x:x.title())
    algorithm = st.radio("Algorithm",["Both","GA","MA"],horizontal=True)
    trials = st.radio("Trials",["Single seed","10 seeds"],horizontal=True)
    seed = st.number_input("Seed",value=1,step=1,disabled=trials=="10 seeds")
    s = DEFAULTS.copy()
    s["population_size"] = st.slider("Population size",4,250,s["population_size"])
    s["dimensions"] = st.slider("Dimensions",2,8,s["dimensions"])
    s["budget"] = st.number_input("Evaluation budget",min_value=4,max_value=50000,value=s["budget"],step=500)
    s["initialization"] = st.selectbox("Initialization",["random","hybrid"])
    with st.expander("Genetic operators",expanded=True):
        s["selection_method"] = st.selectbox("Parent selection",["tournament","rank"])
        s["tournament_size"] = st.slider("Tournament size",2,min(20,s["population_size"]),s["tournament_size"],disabled=s["selection_method"]!="tournament")
        s["crossover_method"] = st.selectbox("Crossover",["single_point","arithmetic","uniform"]+(["two_point"] if s["dimensions"]>=3 else []))
        s["crossover_rate"] = st.slider("Crossover rate",0.,1.,s["crossover_rate"],.01)
        s["mutation_method"] = st.selectbox("Mutation",["gaussian","uniform","boundary"])
        s["mutation_rate"] = st.slider("Mutation rate",0.,1.,s["mutation_rate"],.01)
        s["sigma_fraction"] = st.slider("Sigma fraction",0.,1.,s["sigma_fraction"],.01,disabled=s["mutation_method"]!="gaussian")
    with st.expander("Survivors & local search"):
        s["survivor_method"] = st.selectbox("Survivor selection",["elitist","generational","best_of_both"])
        s["elitism_rate"] = st.slider("Elitism rate",0.,.99,s["elitism_rate"],.01,disabled=s["survivor_method"]!="elitist")
        s["search_method"] = st.selectbox("Local search",["coordinate","diagonal"],disabled=algorithm=="GA")
        s["local_search_rate"] = st.slider("Local search rate",0.,1.,s["local_search_rate"],.01,disabled=algorithm=="GA")
        s["ls_step_fraction"] = st.slider("Step fraction",.001,.1,s["ls_step_fraction"],.001,format="%.3f",disabled=algorithm=="GA")
        s["ls_iterations"] = st.slider("Local search iterations",1,20,s["ls_iterations"],disabled=algorithm=="GA")
    run = st.button("Run experiment",type="primary",use_container_width=True)
    st.caption("Two-point crossover requires ≥3 dimensions. GA skips local search.")

st.caption("FUNCTION OPTIMIZATION  /  GENETIC & MEMETIC ALGORITHMS")
st.title("Evolution Lab")
st.markdown("Compare exploration and local refinement across six benchmark functions.")
if run:
    names = list(FUNCTIONS) if name=="all six" else [name]
    seeds = SEEDS if trials=="10 seeds" else [int(seed)]
    algorithms = ["GA","MA"] if algorithm=="Both" else [algorithm]
    try:
        with st.spinner("Running the selected algorithms…"):
            st.session_state.rows = run_experiment(names,seeds,algorithms,s)
    except Exception as e:
        st.error(str(e))
        st.session_state.pop("rows",None)

if "rows" not in st.session_state:
    a,b,c = st.columns(3)
    a.metric("Benchmark functions",6);b.metric("Algorithms",2);c.metric("Reference minimum","≈ 0")
    st.info("Choose your settings in the sidebar, then select Run experiment. Actual engine results will appear here.")
    st.stop()

rows = st.session_state.rows
view = st.selectbox("View benchmark",list(dict.fromkeys(r["function"] for r in rows)),format_func=str.title)
selected = [r for r in rows if r["function"]==view]
summary = comparison(selected);algs = summary["Algorithm"].tolist()
st.caption(f"Completed {len(rows)} runs · {view.title()} · bounds {BOUNDS[view]} · d = {selected[0]['dimensions']} · budget ≤ {selected[0]['budget']:,} evaluations per run. Results reflect the last completed run.")
cols = st.columns(len(algs)+1)
for col,(_,r) in zip(cols,summary.iterrows()):
    col.metric(f"{r['Algorithm']} · best fitness",f"{r['Best fitness']:.4g}")
cols[-1].metric("Reference minimum","≈ 0")
if len(algs)==2:
    med = summary.set_index("Algorithm")["Median fitness"]
    winner = "Tie" if abs(med.GA-med.MA)<=1e-12 else med.idxmin()
    st.caption(f"Lower median fitness: {winner} · comparison for this experiment only (absolute tie tolerance 1e-12).")

st.subheader("01  /  Convergence analysis")
tab1,tab2,tab3 = st.tabs(["Function evaluations","Separate generations","Fitness distribution"])
with tab1:
    start = max(r["evaluations_over_gens"][0] for r in selected);end = min(r["evaluations_over_gens"][-1] for r in selected)
    fig = go.Figure()
    if start<=end:
        x = np.unique([start,end]+[v for r in selected for v in r["evaluations_over_gens"] if start<=v<=end])
        for alg in algs:
            values = [np.asarray(r["best_over_gens"])[np.searchsorted(r["evaluations_over_gens"],x,side="right")-1] for r in selected if r["algorithm"]==alg]
            curve(fig,x,values,alg)
        st.plotly_chart(chart(fig,"Function evaluations"),use_container_width=True)
    else: st.warning("No shared evaluation interval.")
    st.caption("Median and interquartile range on the shared evaluation interval. Stepwise alignment; no interpolated fitness improvements.")
with tab2:
    for col,alg in zip(st.columns(len(algs)),algs):
        runs = [r["best_over_gens"] for r in selected if r["algorithm"]==alg];n = min(map(len,runs));fig = go.Figure()
        curve(fig,list(range(n)),[r[:n] for r in runs],alg)
        col.markdown(f"**{alg} performance**");col.plotly_chart(chart(fig,"Generation",310),use_container_width=True)
    st.caption("Each algorithm uses its own common generation range across seeds.")
with tab3:
    fig = go.Figure()
    for alg in algs:
        v = [r["best_fitness"] for r in selected if r["algorithm"]==alg]
        fig.add_box(y=np.maximum(v,FLOOR),name=alg,marker_color=COLORS[alg],boxpoints="all",customdata=v,hovertemplate="Fitness: %{customdata:.6g}<extra></extra>")
    st.plotly_chart(chart(fig,"Algorithm"),use_container_width=True)
st.caption("For log plots only, fitness ≤ 10⁻¹² is displayed at 10⁻¹². Tables and exports retain the original values.")

st.subheader("02  /  Performance comparison")
st.dataframe(summary,hide_index=True,use_container_width=True)
st.caption("Sample std is unavailable for a single seed. Engine time excludes population initialization.")
with st.expander("Run details & parameters"):
    st.dataframe(pd.DataFrame(selected).drop(columns=["best_over_gens","evaluations_over_gens"]),hide_index=True,use_container_width=True)
    st.json({k:selected[0][k] for k in DEFAULTS})
st.subheader("03  /  Export results")
a,b = st.columns(2)
a.download_button("Download CSV",pd.DataFrame(rows).to_csv(index=False),"gui_results.csv","text/csv",use_container_width=True)
b.download_button("Download JSON",json.dumps(rows,indent=2,allow_nan=False),"gui_results.json","application/json",use_container_width=True)
