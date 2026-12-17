import pandas as pd
import plotly.express as px


def heatmap(d: pd.DataFrame):
    fig = px.density_heatmap(
        d, x="x", y="y", z="severity", histfunc="sum", color_continuous_scale="Sunset"
    )
    fig.update_yaxes(autorange="reversed")
    return fig
