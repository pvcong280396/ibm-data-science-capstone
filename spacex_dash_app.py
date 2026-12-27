"""SpaceX Launch Records Dashboard. Run: python spacex_dash_app.py, then open http://127.0.0.1:8050"""
import dash
import pandas as pd
import plotly.express as px
from dash import dcc, html
from dash.dependencies import Input, Output

URL = ("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
       "IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_dash.csv")
spacex_df = pd.read_csv(URL)
sites = sorted(spacex_df["Launch Site"].unique())

app = dash.Dash(__name__)
app.title = "SpaceX Launch Records Dashboard"
app.layout = html.Div([
    html.H1("SpaceX Launch Records Dashboard", style={"textAlign": "center", "color": "#503D36", "fontSize": 40}),
    dcc.Dropdown(
        id="site-dropdown",
        options=[{"label": "All Sites", "value": "ALL"}] + [{"label": s, "value": s} for s in sites],
        value="ALL", placeholder="Select a Launch Site here", searchable=True,
    ),
    dcc.Graph(id="success-pie-chart"),
    html.P("Payload range (Kg):"),
    dcc.RangeSlider(id="payload-slider", min=0, max=10000, step=1000,
                    marks={i: str(i) for i in range(0, 10001, 2500)}, value=[0, 10000]),
    dcc.Graph(id="success-payload-scatter-chart"),
])


@app.callback(Output("success-pie-chart", "figure"), Input("site-dropdown", "value"))
def get_pie_chart(site):
    if site == "ALL":
        return px.pie(spacex_df, values="class", names="Launch Site", title="Total Successful Launches by Site")
    counts = spacex_df[spacex_df["Launch Site"] == site]["class"].map({1: "Success", 0: "Failure"}).value_counts()
    return px.pie(values=counts.values, names=counts.index, color=counts.index,
                  color_discrete_map={"Success": "#0072B2", "Failure": "#D55E00"},
                  title=f"Success vs. Failure for {site}")


@app.callback(Output("success-payload-scatter-chart", "figure"),
              [Input("site-dropdown", "value"), Input("payload-slider", "value")])
def get_scatter_chart(site, payload):
    data = spacex_df[spacex_df["Payload Mass (kg)"].between(*payload)]
    if site != "ALL":
        data = data[data["Launch Site"] == site]
    name = "All Sites" if site == "ALL" else site
    return px.scatter(data, x="Payload Mass (kg)", y="class", color="Booster Version Category",
                      title=f"Correlation between Payload and Success for {name}")


if __name__ == "__main__":
    app.run(debug=False, port=8050)
