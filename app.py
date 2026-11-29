import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, ctx
from prep import (raw, panel, CTX, spearman_table, build_profile, region_distance,
                  outlier_score, mds_xy, BLOCKS)

LABEL = {"forest_area_pct": "Forest %", "agricultural_land_pct": "Agricultural land %",
         "internet_users_pct": "Internet users %", "co2_emissions_tonnes_per_capita": "CO₂ t/capita"}
# colour-blind-safe qualitative palette (Okabe-Ito), used for countries/regions
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
GREY = "#B8BEC6"
YMIN, YMAX = int(raw.year.min()), int(raw.year.max())
CMIN, CMAX = int(panel.year.min()), int(panel.year.max())
ctry_n = panel.groupby("country").size()
T3_COUNTRIES = sorted(ctry_n[ctry_n >= 5].index)

app = Dash(__name__, suppress_callback_exceptions=True)
app.title = "CarnivoreScope"

def card(*c): return html.Div(c, style={"background": "white", "border": "1px solid #dde1e6",
                                         "borderRadius": 8, "padding": 10})
def lab(t): return html.Div(t, style={"fontSize": 12, "fontWeight": 600, "margin": "8px 0 2px"})

# ----------------------------------------------------------------------------- T3
t3 = html.Div([
    html.Div([
        card(lab("Countries (up to 3 to compare)"),
             dcc.Dropdown(T3_COUNTRIES, ["India"], multi=True, id="t3-ctry"),
             lab("Year range"),
             dcc.RangeSlider(CMIN, CMAX, 1, value=[CMIN, CMAX], id="t3-years",
                             marks={y: str(y) for y in range(1990, 2019, 7)},
                             tooltip={"placement": "bottom"}),
             lab("Scatterplot indicator (x-axis)"),
             dcc.Dropdown([{"label": v, "value": k} for k, v in LABEL.items()],
                          "forest_area_pct", clearable=False, id="t3-ind"),
             lab("Scale"),
             dcc.RadioItems([{"label": " Raw units", "value": "raw"},
                             {"label": " Index (first year = 100)", "value": "idx"}],
                            "raw", id="t3-scale"),
             html.P("Context data only exists for country-years with ≥1 attack (1990–2018). "
                    "Correlation is shown only for n ≥ 8.", style={"fontSize": 11, "color": "#666"}),
             ), 
        ], style={"width": 260, "flexShrink": 0}),
    html.Div([
        card(dcc.Graph(id="t3-stack", style={"height": 640})),
    ], style={"flex": 1.4, "minWidth": 0}),
    html.Div([
        card(dcc.Graph(id="t3-conn", style={"height": 330})),
        html.Div(style={"height": 10}),
        card(dcc.Graph(id="t3-rho", style={"height": 300})),
    ], style={"flex": 1, "minWidth": 0}),
], style={"display": "flex", "gap": 10})

def t3_data(ctrys, yrs):
    d = panel[panel.country.isin(ctrys) & panel.year.between(*yrs)].sort_values("year")
    return d

@app.callback(Output("t3-stack", "figure"), Input("t3-ctry", "value"), Input("t3-years", "value"),
              Input("t3-scale", "value"))
def t3_stack(ctrys, yrs, scale):
    ctrys = (ctrys or [])[:3]
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=["Attacks per year (bars) + 3-yr mean (line)"] + list(LABEL.values()))
    for i, c in enumerate(ctrys):
        d = t3_data([c], yrs); col = PAL[i]
        if d.empty: continue
        full = d.set_index("year")["attacks"].reindex(range(yrs[0], yrs[1] + 1))
        base = full.dropna().iloc[0] if scale == "idx" and full.notna().any() else 1
        v = full / base * 100 if scale == "idx" else full
        fig.add_bar(x=v.index, y=v, marker_color=col, opacity=.35, name=c, legendgroup=c,
                    hovertemplate="%{x}: %{y:.0f}<extra>" + c + "</extra>", row=1, col=1)
        fig.add_scatter(x=v.index, y=v.rolling(3, center=True, min_periods=1).mean(), mode="lines",
                        line=dict(color=col, width=2), legendgroup=c, showlegend=False,
                        hoverinfo="skip", row=1, col=1)
        for r, k in enumerate(CTX, start=2):
            y = d[k] / d[k].iloc[0] * 100 if scale == "idx" and d[k].iloc[0] else d[k]
            fig.add_scatter(x=d.year, y=y, mode="lines+markers", line=dict(color=col, width=2),
                            marker=dict(size=5), name=c, legendgroup=c, showlegend=False,
                            hovertemplate="%{x}: %{y:.1f}<extra>" + c + "</extra>", row=r, col=1)
    fig.update_layout(template="simple_white", margin=dict(l=45, r=10, t=30, b=30), hovermode="x unified",
                      legend=dict(orientation="h", y=1.07), bargap=.15)
    fig.update_xaxes(range=[yrs[0] - .5, yrs[1] + .5])
    fig.update_annotations(font_size=12, xanchor="left", x=0)
    return fig

@app.callback(Output("t3-conn", "figure"), Input("t3-ctry", "value"), Input("t3-years", "value"),
              Input("t3-ind", "value"))
def t3_conn(ctrys, yrs, ind):
    fig = go.Figure()
    for i, c in enumerate((ctrys or [])[:3]):
        d = t3_data([c], yrs)
        fig.add_scatter(x=d[ind], y=d.attacks, mode="lines+markers", name=c,
                        line=dict(color=PAL[i], width=1, dash="dot"),
                        marker=dict(size=9, color=d.year, colorscale="Viridis", cmin=yrs[0], cmax=yrs[1],
                                    line=dict(color=PAL[i], width=2),
                                    colorbar=dict(title="Year", thickness=10, len=.8) if i == 0 else None,
                                    showscale=(i == 0)),
                        text=d.year, hovertemplate="%{text}<br>x=%{x:.1f}, attacks=%{y}<extra>" + c + "</extra>")
    fig.update_layout(template="simple_white", title=dict(text="Connected scatterplot (path in year order)", font_size=13),
                      xaxis_title=LABEL[ind], yaxis_title="Attacks / year", margin=dict(l=45, r=10, t=40, b=40),
                      legend=dict(orientation="h", y=-.25))
    return fig

@app.callback(Output("t3-rho", "figure"), Input("t3-ctry", "value"), Input("t3-years", "value"))
def t3_rho(ctrys, yrs):
    fig = go.Figure()
    for i, c in enumerate((ctrys or [])[:3]):
        d = t3_data([c], yrs); t = spearman_table(d)
        ok = t.n >= 8
        fig.add_bar(y=[LABEL[k] for k in t.indicator], x=np.where(ok, t.rho, np.nan), orientation="h",
                    name=f"{c} (n={len(d)})", marker_color=PAL[i],
                    hovertemplate="ρ=%{x:.2f}<extra>" + c + "</extra>")
        if not ok.all():
            fig.add_annotation(x=0, y=0, text=f"{c}: n={len(d)} < 8, ρ hidden", showarrow=False,
                               yshift=-30 * (i + 1), font=dict(size=10, color="#b00"))
    fig.update_layout(template="simple_white", barmode="group", margin=dict(l=130, r=10, t=40, b=60),
                      title=dict(text="Spearman ρ: attacks vs indicator", font_size=13),
                      xaxis=dict(range=[-1, 1], zeroline=True, zerolinewidth=2, title="ρ (−1 … +1)"),
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-.35))
    return fig

# ----------------------------------------------------------------------------- T5
SLIDERS = [("species", "Species mix"), ("hum_activity_macro_categories", "Victim activity"),
           ("location", "Location type"), ("month", "Month (seasonality)"), ("fatality", "Fatality rate")]
t5 = html.Div([
    html.Div([
        card(lab("Region unit"),
             dcc.RadioItems([{"label": " Country / state", "value": "country"},
                             {"label": " Macro-area", "value": "macro-area"}], "country", id="t5-unit"),
             lab("Min. attacks per region"), dcc.Slider(10, 100, 10, value=30, id="t5-minn",
                                                         tooltip={"placement": "bottom"}),
             lab("Years"), dcc.RangeSlider(YMIN, YMAX, 1, value=[YMIN, YMAX], id="t5-years",
                                           marks={y: str(y) for y in range(1950, 2020, 10)},
                                           tooltip={"placement": "bottom"}),
             lab("Reference region (also: click a point)"), dcc.Dropdown(id="t5-ref", clearable=False),
             lab("How many matches to compare"), dcc.Slider(1, 3, 1, value=2, id="t5-k"),
             html.Hr(), html.B("What counts as “similar”? (weights)", style={"fontSize": 12}),
             *[html.Div([lab(t), dcc.Slider(0, 3, .5, value=1, id=f"w-{k}",
                                            marks={0: "off", 1: "1", 3: "3"})]) for k, t in SLIDERS],
             html.P("A region with no recorded data for a block (e.g. location) is compared on the other blocks.",
                    style={"fontSize": 11, "color": "#666"}),
             ),
    ], style={"width": 260, "flexShrink": 0}),
    html.Div([
        card(dcc.Graph(id="t5-mds", style={"height": 400})),
        html.Div(style={"height": 10}),
        card(dcc.Graph(id="t5-prof", style={"height": 460})),
    ], style={"flex": 1.5, "minWidth": 0}),
    html.Div([card(dcc.Graph(id="t5-rank", style={"height": 880}))], style={"flex": 1, "minWidth": 0}),
], style={"display": "flex", "gap": 10})

def t5_compute(unit, minn, yrs, weights):
    df = raw[raw.year.between(*yrs) & raw[unit].notna()]
    prof, n = build_profile(df, unit, minn)
    if len(prof) < 3: return prof, n, None, None, None
    D = region_distance(prof, weights)
    D = D.dropna(how="all").dropna(axis=1, how="all")
    xy = mds_xy(D.fillna(D.max().max()))
    return prof, n, D, xy, outlier_score(D)

WKEYS = [k for k, _ in SLIDERS]
WIN = [Input(f"w-{k}", "value") for k in WKEYS]

@app.callback(Output("t5-ref", "options"), Output("t5-ref", "value"),
              Input("t5-unit", "value"), Input("t5-minn", "value"), Input("t5-years", "value"),
              Input("t5-mds", "clickData"), State("t5-ref", "value"))
def t5_ref(unit, minn, yrs, click, cur):
    df = raw[raw.year.between(*yrs) & raw[unit].notna()]
    n = df.groupby(unit).size(); regs = sorted(n[n >= minn].index)
    if ctx.triggered_id == "t5-mds" and click:
        cur = click["points"][0]["customdata"][0]
    if cur not in regs: cur = "India" if "India" in regs else (regs[0] if regs else None)
    return regs, cur

@app.callback(Output("t5-mds", "figure"), Output("t5-rank", "figure"), Output("t5-prof", "figure"),
              Input("t5-unit", "value"), Input("t5-minn", "value"), Input("t5-years", "value"),
              Input("t5-ref", "value"), Input("t5-k", "value"), *WIN)
def t5_update(unit, minn, yrs, ref, k, *w):
    weights = {a: b for a, b in zip(WKEYS, w) if b > 0} or {"species": 1}
    prof, n, D, xy, out = t5_compute(unit, minn, yrs, weights)
    empty = go.Figure().update_layout(template="simple_white", title="Not enough regions – lower the minimum n")
    if D is None or ref not in D.index: return empty, empty, empty
    sim = D[ref].drop(ref).sort_values(); top = list(sim.index[:k])
    # --- MDS map
    fig = go.Figure()
    rest = [r for r in xy.index if r != ref and r not in top]
    fig.add_scatter(x=xy.loc[rest, "x"], y=xy.loc[rest, "y"], mode="markers+text", text=rest,
                    textposition="top center", textfont=dict(size=9, color="#555"),
                    marker=dict(size=np.sqrt(n.loc[rest]) * 2.2, color=out.loc[rest], colorscale="Greys",
                                cmin=0, cmax=out.max(), line=dict(color="#666", width=1),
                                colorbar=dict(title="Outlier<br>score", thickness=10, len=.7)),
                    customdata=np.c_[rest, n.loc[rest], out.loc[rest].round(3)],
                    hovertemplate="%{customdata[0]}<br>n=%{customdata[1]}<br>outlier score=%{customdata[2]}<extra></extra>",
                    showlegend=False)
    for r, col, nm in [(top, PAL[1], "closest matches"), ([ref], PAL[0], "reference")]:
        fig.add_scatter(x=xy.loc[r, "x"], y=xy.loc[r, "y"], mode="markers+text", text=r, name=nm,
                        textposition="top center", textfont=dict(size=11),
                        marker=dict(size=np.sqrt(n.loc[r]) * 2.2, color=col, line=dict(color="black", width=2)),
                        customdata=np.c_[r, n.loc[r], out.loc[r].round(3)],
                        hovertemplate="%{customdata[0]}<br>n=%{customdata[1]}<br>outlier score=%{customdata[2]}<extra></extra>")
    for r in top:
        fig.add_shape(type="line", x0=xy.loc[ref, "x"], y0=xy.loc[ref, "y"], x1=xy.loc[r, "x"], y1=xy.loc[r, "y"],
                      line=dict(color=PAL[1], dash="dot", width=1))
    fig.update_layout(template="simple_white", title=dict(text="Region map: closer = more similar (MDS) · size = n · grey = outlier score", font_size=13),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-.02), clickmode="event")
    # --- ranking
    order = list(sim.index)[::-1]
    cols = [PAL[1] if r in top else GREY for r in order]
    rk = go.Figure(go.Bar(y=order, x=sim[order], orientation="h", marker_color=cols,
                          customdata=n.loc[order], hovertemplate="%{y}: distance %{x:.3f}<br>n=%{customdata}<extra></extra>"))
    rk.update_layout(template="simple_white", title=dict(text=f"Distance to {ref} (shorter = more similar)", font_size=13),
                     xaxis_title="Weighted Jensen–Shannon distance", margin=dict(l=100, r=10, t=40, b=40))
    # --- profile comparison
    sel = [ref] + top; cc = {ref: PAL[0], **{r: PAL[1:][i] for i, r in enumerate(top)}}
    blocks = [b for b in BLOCKS if b in weights]
    names = {"species": "Species", "hum_activity_macro_categories": "Victim activity", "location": "Location", "month": "Month"}
    pf = make_subplots(rows=2, cols=2, subplot_titles=[names[b] + " (share of attacks)" for b in BLOCKS],
                       horizontal_spacing=.18, vertical_spacing=.14)
    for bi, b in enumerate(BLOCKS):
        rr, cl = bi // 2 + 1, bi % 2 + 1
        columns = [c for c in prof.columns if c.startswith(b + "|")]
        if b == "month": columns = sorted(columns, key=lambda c: int(float(c.split("|")[1])))
        else:  # keep only categories that matter for the selected regions
            columns = sorted(columns, key=lambda c: -prof.loc[sel, c].max())[:7]
        cats = [c.split("|")[1].replace(".0", "") for c in columns]
        for r in sel:
            vals = prof.loc[r, columns]
            if b == "month":
                pf.add_scatter(x=cats, y=vals, mode="lines+markers", line=dict(color=cc[r], width=2),
                               name=r, legendgroup=r, showlegend=False, row=rr, col=cl)
            else:
                pf.add_bar(y=cats, x=vals, orientation="h", marker_color=cc[r], name=r, legendgroup=r,
                           showlegend=(bi == 0), row=rr, col=cl)
        if b != "month": pf.update_yaxes(autorange="reversed", row=rr, col=cl, tickfont_size=9)
    pf.update_xaxes(tickformat=".0%")
    pf.update_layout(template="simple_white", barmode="group", margin=dict(l=10, r=10, t=40, b=20),
                     legend=dict(orientation="h", y=1.12), bargap=.2)
    return fig, rk, pf

app.layout = html.Div([
    html.H2("CarnivoreScope", style={"margin": "6px 0"}),
    html.Div("Large-carnivore attacks on humans, 1950–2019 · conservation-planner view",
             style={"color": "#666", "marginBottom": 8, "fontSize": 13}),
    dcc.Tabs(id="tabs", value="t3", children=[
        dcc.Tab(label="T3 · Environmental context vs. reporting", value="t3"),
        dcc.Tab(label="T5 · Regions with similar attack patterns", value="t5")]),
    html.Div(id="body", style={"paddingTop": 10}),
], style={"fontFamily": "Inter, Helvetica, Arial, sans-serif", "padding": 14, "background": "#f4f5f7"})

@app.callback(Output("body", "children"), Input("tabs", "value"))
def tab(v): return t3 if v == "t3" else t5

if __name__ == "__main__":
    app.run(debug=False, port=8050)
