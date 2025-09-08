import os
import io
import numpy as np
import pandas as pd

from dash import Dash, dcc, html, Input, Output, State, dash_table, no_update, ctx
import plotly.express as px

from agri_simulator import run_simulation

APP_TITLE = "Dashboard Prestazioni - Settore Primario (Plus - Fix)"
DEFAULT_REGION = "Azienda-Demo"
DATE_START = "2024-03-01"
DATE_END = "2024-10-31"
N_FIELDS = 8

USE_CSV = True
ENV_CSV = "dati_ambientali.csv"
PROD_CSV = "dati_produzione.csv"

def init_frames():
    if USE_CSV and os.path.exists(ENV_CSV) and os.path.exists(PROD_CSV):
        env_df = pd.read_csv(ENV_CSV, parse_dates=["date"])
        prod_df = pd.read_csv(PROD_CSV, parse_dates=["date"])
    else:
        frames = run_simulation(start=DATE_START, end=DATE_END, region=DEFAULT_REGION, n_fields=N_FIELDS)
        env_df = frames["environment"]
        prod_df = frames["production"]
    return env_df, prod_df

def df_to_json(df: pd.DataFrame) -> str:
    return df.to_json(date_format="iso", orient="split")

def df_from_json(s: str) -> pd.DataFrame:
    return pd.read_json(s, orient="split")

def compute_kpis(prod_df_filtered: pd.DataFrame):
    if prod_df_filtered.empty:
        return dict(resa_media_ha=np.nan, resa_totale_t=np.nan, acqua_media_mm=np.nan, durata_media_giorni=np.nan, n_campi=0)
    harvest = prod_df_filtered[prod_df_filtered.get("harvest", 0) == 1].copy()
    if harvest.empty:
        harvest = prod_df_filtered.copy()
    resa_media_ha = harvest["yield_t_ha_final"].dropna().mean()
    resa_totale_t = harvest["yield_t_final"].dropna().sum()
    acqua_media_mm = harvest["water_cum_mm"].dropna().mean()
    durata = prod_df_filtered.groupby("field_id")["date"].nunique()
    durata_media_giorni = durata.mean() if not durata.empty else np.nan
    n_campi = prod_df_filtered["field_id"].nunique()
    return dict(
        resa_media_ha=round(float(resa_media_ha) if pd.notna(resa_media_ha) else np.nan, 2),
        resa_totale_t=round(float(resa_totale_t) if pd.notna(resa_totale_t) else np.nan, 2),
        acqua_media_mm=round(float(acqua_media_mm) if pd.notna(acqua_media_mm) else np.nan, 1),
        durata_media_giorni=round(float(durata_media_giorni) if pd.notna(durata_media_giorni) else np.nan, 1),
        n_campi=int(n_campi),
    )

def make_kpi_card(title: str, value, suffix: str = ""):
    display = "-" if (value is None or (isinstance(value, float) and np.isnan(value))) else f"{value}{suffix}"
    return html.Div(
        className="kpi-card",
        children=[html.Div(title, className="kpi-title"), html.Div(display, className="kpi-value")],
        style={"padding": "14px 18px", "borderRadius": "16px", "boxShadow": "0 6px 16px rgba(0,0,0,0.08)",
               "background": "white", "display": "flex", "flexDirection": "column", "gap": "6px", "minWidth": "180px"}
    )

app = Dash(__name__)
app.title = APP_TITLE

app.layout = html.Div(
    style={"fontFamily": "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial", "background": "#f6f7fb", "minHeight": "100vh"},
    children=[
        dcc.Store(id="env-store"),
        dcc.Store(id="prod-store"),
        html.Div(style={"padding": "16px 24px", "background": "white", "boxShadow": "0 2px 10px rgba(0,0,0,0.06)"},
                 children=[html.H1(APP_TITLE, style={"margin": 0, "fontSize": "22px"}), html.Div(DEFAULT_REGION, style={"color": "#666", "fontSize": "14px"})]),
        html.Div(style={"padding": "16px 24px", "display": "grid", "gridTemplateColumns": "repeat(6, 1fr)", "gap": "12px", "alignItems": "center"},
                 children=[
                     html.Div([html.Label("Coltura"), dcc.Dropdown(id="flt-crop", multi=True, placeholder="Tutte")]),
                     html.Div([html.Label("Campo"), dcc.Dropdown(id="flt-field", multi=True, placeholder="Tutti")]),
                     html.Div([html.Label("Intervallo date"), dcc.DatePickerRange(id="flt-date")]),
                     html.Div([html.Label("KPI da mostrare"), dcc.Checklist(
                         id="kpi-select",
                         options=[
                             {"label": " Resa media", "value": "resa_media_ha"},
                             {"label": " Resa totale", "value": "resa_totale_t"},
                             {"label": " Acqua media", "value": "acqua_media_mm"},
                             {"label": " Durata media", "value": "durata_media_giorni"},
                             {"label": " N° campi", "value": "n_campi"},
                         ],
                         value=["resa_media_ha", "resa_totale_t", "acqua_media_mm", "durata_media_giorni", "n_campi"],
                         style={"marginTop": "8px"}
                     )]),
                     html.Div([html.Label("Azioni"), html.Button("Rigenera dati", id="btn-regenera")]),
                     html.Div([html.Label("Download"),
                               html.Div([
                                   html.Button("Env CSV", id="btn-dl-env-csv", n_clicks=0, style={"marginRight": "6px"}),
                                   html.Button("Prod CSV", id="btn-dl-prod-csv", n_clicks=0, style={"marginRight": "6px"}),
                                   html.Button("Env Parquet", id="btn-dl-env-parq", n_clicks=0, style={"marginRight": "6px"}),
                                   html.Button("Prod Parquet", id="btn-dl-prod-parq", n_clicks=0),
                               ], style={"display": "flex", "gap": "6px", "flexWrap": "wrap"})]),
                 ]),
        html.Div(id="kpi-row", style={"display": "flex", "gap": "12px", "padding": "0 24px", "flexWrap": "wrap"}, children=[]),
        html.Div(style={"display": "grid", "gridTemplateColumns": "2fr 1fr", "gap": "12px", "padding": '16px 24px'},
                 children=[
                     html.Div(className="card", style={"padding": "12px", "borderRadius": "14px", "background": "white", "boxShadow": "0 6px 16px rgba(0,0,0,0.06)"},
                              children=[html.H3("Andamento ambientale", style={"marginTop": 0}),
                                        dcc.Graph(id="fig-env", style={"height": "360px"})]),
                     html.Div(className="card", style={"padding": "12px", "borderRadius": "14px", "background": "white", "boxShadow": "0 6px 16px rgba(0,0,0,0.06)"},
                              children=[html.H3("Rese per campo (finali)", style={"marginTop": 0}),
                                        dcc.Graph(id="fig-yield-bar", style={"height": "360px"})]),
                 ]),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px", "padding": "0 24px 24px"},
                 children=[
                     html.Div(className="card", style={"padding": "12px", "borderRadius": "14px", "background": "white", "boxShadow": "0 6px 16px rgba(0,0,0,0.06)"},
                              children=[html.H3("GDD cumulati (per campo)", style={"marginTop": 0}),
                                        dcc.Graph(id="fig-gdd", style={"height": "340px"})]),
                     html.Div(className="card", style={"padding": "12px", "borderRadius": "14px", "background": "white", "boxShadow": "0 6px 16px rgba(0,0,0,0.06)"},
                              children=[html.H3("Acqua cumulata vs Resa", style={"marginTop": 0}),
                                        dcc.Graph(id="fig-water-yield", style={"height": "340px"})]),
                 ]),
        html.Div(style={"padding": "0 24px 24px"},
                 children=[html.Div(className="card", style={"padding": "12px", "borderRadius": "14px", "background": "white", "boxShadow": "0 6px 16px rgba(0,0,0,0.06)"},
                                    children=[html.H3("Dettaglio records (tabella)", style={"marginTop": 0}),
                                              dash_table.DataTable(id="tbl", page_size=10, style_table={"overflowX": "auto"})])]),
        dcc.Download(id="download-data")
    ])

def _apply_filters(env_df, prod_df, crops, fields, start_date, end_date):
    env_f = env_df.copy()
    prod_f = prod_df.copy()
    if crops:
        prod_f = prod_f[prod_f["crop"].isin(crops)]
    if fields:
        prod_f = prod_f[prod_f["field_id"].isin(fields)]
    if start_date:
        env_f = env_f[env_f["date"] >= pd.to_datetime(start_date)]
        prod_f = prod_f[prod_f["date"] >= pd.to_datetime(start_date)]
    if end_date:
        env_f = env_f[env_f["date"] <= pd.to_datetime(end_date)]
        prod_f = prod_f[prod_f["date"] <= pd.to_datetime(end_date)]
    return env_f, prod_f

# Inizializzazione dati e filtri
@app.callback(
    Output("env-store", "data"),
    Output("prod-store", "data"),
    Output("flt-crop", "options"),
    Output("flt-field", "options"),
    Output("flt-date", "start_date"),
    Output("flt-date", "end_date"),
    Input("btn-regenera", "n_clicks"),
    prevent_initial_call=False
)
def init_or_regen(_n_clicks):
    env_df, prod_df = init_frames()
    crops = [{"label": c, "value": c} for c in sorted(prod_df["crop"].dropna().unique().tolist())]
    fields = [{"label": f, "value": f} for f in sorted(prod_df["field_id"].dropna().unique().tolist())]
    start_date = pd.to_datetime(prod_df["date"].min())
    end_date = pd.to_datetime(prod_df["date"].max())
    return df_to_json(env_df), df_to_json(prod_df), crops, fields, start_date, end_date

# Refresh su cambi filtri o rigenerazione (niente timer)
@app.callback(
    Output("kpi-row", "children"),
    Output("fig-env", "figure"),
    Output("fig-yield-bar", "figure"),
    Output("fig-gdd", "figure"),
    Output("fig-water-yield", "figure"),
    Output("tbl", "data"),
    Output("tbl", "columns"),
    Input("env-store", "data"),
    Input("prod-store", "data"),
    State("flt-crop", "value"),
    State("flt-field", "value"),
    State("flt-date", "start_date"),
    State("flt-date", "end_date"),
    State("kpi-select", "value"),
)
def refresh(env_json, prod_json, crops, fields, start_date, end_date, kpi_selected):
    if env_json is None or prod_json is None:
        return no_update, no_update, no_update, no_update, no_update, no_update, no_update
    env_df = df_from_json(env_json)
    prod_df = df_from_json(prod_json)
    env_f, prod_f = _apply_filters(env_df, prod_df, crops, fields, start_date, end_date)
    kpis = compute_kpis(prod_f)

    titles = {
        "resa_media_ha": "Resa media (t/ha)",
        "resa_totale_t": "Resa totale (t)",
        "acqua_media_mm": "Acqua media (mm)",
        "durata_media_giorni": "Durata media (gg)",
        "n_campi": "N° campi",
    }
    order = ["resa_media_ha","resa_totale_t","acqua_media_mm","durata_media_giorni","n_campi"]
    kpi_children = [make_kpi_card(titles[k], kpis[k]) for k in order if k in (kpi_selected or [])]

    # Figure ambiente
    if env_f.empty:
        fig_env = px.line(pd.DataFrame({"date": [], "t_mean": []}), x="date", y="t_mean")
    else:
        fig_env = px.line(env_f, x="date", y="t_mean", labels={"t_mean": "Temperatura media (°C)", "date": "Data"})
        if "prcp_mm" in env_f.columns:
            bar = px.bar(env_f, x="date", y="prcp_mm", labels={"prcp_mm": "Pioggia (mm)", "date": "Data"})
            for tr in bar.data:
                tr.yaxis = "y2"
                fig_env.add_trace(tr)
            fig_env.update_layout(yaxis=dict(title="Temperatura (°C)"), yaxis2=dict(title="Pioggia (mm)", overlaying="y", side="right"),
                                margin=dict(l=10, r=10, t=30, b=10), uirevision="keep")

    # Bar rese finali per campo: fallback pulito senza usare 'or' su DataFrame
    harvest = prod_f[prod_f.get("harvest", 0) == 1].dropna(subset=["yield_t_ha_final"])
    bar_source = harvest if not harvest.empty else prod_f
    if bar_source.empty:
        fig_y = px.bar(pd.DataFrame({"field_id": [], "yield_t_ha_final": []}), x="field_id", y="yield_t_ha_final")
    else:
        fig_y = px.bar(bar_source, x="field_id", y="yield_t_ha_final", color="crop",
                       labels={"yield_t_ha_final": "Resa (t/ha)", "field_id": "Campo", "crop": "Coltura"})
    fig_y.update_layout(margin=dict(l=10, r=10, t=30, b=10), uirevision="keep")

    # GDD cumulati
    if prod_f.empty:
        fig_gdd = px.line(pd.DataFrame({"date": [], "gdd_cum": [], "field_id": []}), x="date", y="gdd_cum", color="field_id")
    else:
        fig_gdd = px.line(prod_f, x="date", y="gdd_cum", color="field_id",
                        labels={"gdd_cum": "GDD cumulati", "date": "Data", "field_id": "Campo"})
    fig_gdd.update_layout(margin=dict(l=10, r=10, t=30, b=10), uirevision="keep")

    # Acqua vs Resa
    sc = prod_f[prod_f.get("harvest", 0) == 1].dropna(subset=["water_cum_mm", "yield_t_ha_final"])
    if sc.empty:
        fig_sc = px.scatter(pd.DataFrame({"water_cum_mm": [], "yield_t_ha_final": []}), x="water_cum_mm", y="yield_t_ha_final")
    else:
        fig_sc = px.scatter(sc, x="water_cum_mm", y="yield_t_ha_final", color="crop", hover_data=["field_id"],
                            labels={"water_cum_mm": "Acqua cumulata (mm)", "yield_t_ha_final": "Resa (t/ha)"})
    fig_sc.update_layout(margin=dict(l=10, r=10, t=30, b=10), uirevision="keep")

    # Tabella
    cols = ["date", "field_id", "crop", "area_ha", "t_mean", "rh", "prcp_mm", "gdd_cum", "water_cum_mm", "yield_t_ha_final"]
    view = prod_f.sort_values(["field_id", "date"]).groupby("field_id").tail(1)
    data = view[[c for c in cols if c in view.columns]].to_dict("records")
    columns = [{"name": c, "id": c} for c in [c for c in cols if c in view.columns]]

    return kpi_children, fig_env, fig_y, fig_gdd, fig_sc, data, columns

# Download CSV/Parquet con ctx (Dash 3)
@app.callback(
    Output("download-data", "data"),
    Input("btn-dl-env-csv", "n_clicks"),
    Input("btn-dl-prod-csv", "n_clicks"),
    Input("btn-dl-env-parq", "n_clicks"),
    Input("btn-dl-prod-parq", "n_clicks"),
    State("env-store", "data"),
    State("prod-store", "data"),
    prevent_initial_call=True
)
def download(env_csv_clicks, prod_csv_clicks, env_parq_clicks, prod_parq_clicks, env_json, prod_json):
    triggered = ctx.triggered_id
    if triggered is None:
        return no_update
    env_df = df_from_json(env_json) if env_json else pd.DataFrame()
    prod_df = df_from_json(prod_json) if prod_json else pd.DataFrame()

    if triggered == "btn-dl-env-csv":
        return dcc.send_data_frame(env_df.to_csv, "environment.csv", index=False)
    if triggered == "btn-dl-prod-csv":
        return dcc.send_data_frame(prod_df.to_csv, "production.csv", index=False)
    if triggered == "btn-dl-env-parq":
        import pyarrow as pa, pyarrow.parquet as pq
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pandas(env_df), buf)
        buf.seek(0)
        return dict(content=buf.read(), filename="environment.parquet", type="application/octet-stream")
    if triggered == "btn-dl-prod-parq":
        import pyarrow as pa, pyarrow.parquet as pq
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pandas(prod_df), buf)
        buf.seek(0)
        return dict(content=buf.read(), filename="production.parquet", type="application/octet-stream")
    return no_update

if __name__ == "__main__":
    app.run(debug=True)
