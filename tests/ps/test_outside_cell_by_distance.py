import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import spatialdata as sd
from anndata import AnnData
from shapely.geometry import box
from spatialdata.models import PointsModel, ShapesModel, TableModel

import segtraq as st


def _make_sdata():
    """Two 10 x 10 cells side by side; transcripts at known distances outside their own cell."""
    cells = ["a", "b"]
    obs = pd.DataFrame({"cell_id": cells}, index=[str(i) for i in range(len(cells))])
    table = TableModel.parse(AnnData(X=np.ones((2, 2)), obs=obs, var=pd.DataFrame(index=["G1", "G2"])))

    shapes = gpd.GeoDataFrame(
        {"geometry": [box(0, 0, 10, 10), box(20, 0, 30, 10)]}, index=pd.Index(cells, name="cell_id")
    )

    # cell a: 4 transcripts inside, 1 at 0.3 outside, 1 at 1.5 outside, 1 at 6 outside, 1 on the boundary
    # cell b: 2 transcripts inside; plus 1 unassigned transcript far away
    rows = [
        (5, 5, "a"),
        (2, 2, "a"),
        (8, 8, "a"),
        (3, 7, "a"),
        (10.3, 5, "a"),
        (11.5, 5, "a"),
        (16, 5, "a"),
        (10, 5, "a"),
        (25, 5, "b"),
        (22, 3, "b"),
        (50, 50, "UNASSIGNED"),
    ]
    df = pd.DataFrame(rows, columns=["x", "y", "cell_id"])
    df["feature_name"] = ["G1", "G2"] * 5 + ["G1"]
    points = PointsModel.parse(df, coordinates={"x": "x", "y": "y"}, feature_key="feature_name")

    return sd.SpatialData(
        points={"transcripts": points},
        shapes={"cell_boundaries": ShapesModel.parse(shapes)},
        tables={"table": table},
    )


def test_outside_cell_by_distance_values():
    sdata = _make_sdata()
    out = st.ps.outside_cell_by_distance(sdata, distances=(0, 0.5, 1, 5, 10), inplace=False).set_index("cell_id")

    a, b = out.loc["a"], out.loc["b"]
    assert a["num_total_all_genes"] == 8
    # a point on the boundary is not outside
    assert a["perc_outside_cell_gt_0um_all_genes"] == pytest.approx(100 * 3 / 8)
    assert a["perc_outside_cell_gt_0.5um_all_genes"] == pytest.approx(100 * 2 / 8)
    assert a["perc_outside_cell_gt_1um_all_genes"] == pytest.approx(100 * 2 / 8)
    assert a["perc_outside_cell_gt_5um_all_genes"] == pytest.approx(100 * 1 / 8)
    assert a["perc_outside_cell_gt_10um_all_genes"] == 0
    assert b["perc_outside_cell_gt_0um_all_genes"] == 0
    # the unassigned transcript is ignored
    assert set(out.index) == {"a", "b"}


def test_outside_cell_by_distance_inplace_stores_obs_and_uns():
    sdata = _make_sdata()
    st.ps.outside_cell_by_distance(sdata, distances=1, inplace=True)

    table = sdata.tables["table"]
    col = "perc_outside_cell_gt_1um_all_genes"
    assert col in table.obs.columns
    assert table.obs.set_index("cell_id").loc["a", col] == pytest.approx(25.0)
    # over all 10 assigned transcripts, 2 lie more than 1 um outside
    assert table.uns[col] == pytest.approx(20.0)


def test_outside_cell_by_distance_negative_distance_raises():
    with pytest.raises(ValueError, match=">= 0"):
        st.ps.outside_cell_by_distance(_make_sdata(), distances=-1)
