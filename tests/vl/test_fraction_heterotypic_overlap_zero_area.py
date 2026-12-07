import geopandas as gpd
import numpy as np
import pandas as pd
import spatialdata as sd
from anndata import AnnData
from shapely.geometry import Polygon
from spatialdata.models import ShapesModel, TableModel

import segtraq as st


def _square(x0, y0, size=1.0):
    return Polygon([(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)])


def _degenerate(x0, y0):
    # a polygon with zero area (all vertices on one line)
    return Polygon([(x0, y0), (x0 + 1, y0), (x0 + 2, y0)])


def _make_sdata():
    cell_ids = ["a", "b", "zero"]
    obs = pd.DataFrame({"cell_id": cell_ids, "transferred_cell_type": ["T", "B", "T"]})
    obs.index = obs.index.astype(str)
    table = TableModel.parse(AnnData(X=np.ones((3, 1)), obs=obs))

    # z0: cells a and zero; z1: cell b overlapping a fully. Cell "zero" has zero area in all layers.
    z0 = gpd.GeoDataFrame(
        {"geometry": [_square(0, 0), _degenerate(10, 10)]}, index=pd.Index(["a", "zero"], name="cell_id")
    )
    z1 = gpd.GeoDataFrame(
        {"geometry": [_degenerate(10, 10), _square(0, 0)]}, index=pd.Index(["zero", "b"], name="cell_id")
    )
    return sd.SpatialData(
        shapes={"z0": ShapesModel.parse(z0), "z1": ShapesModel.parse(z1)},
        tables={"table": table},
    )


def test_fraction_heterotypic_overlap_cell_with_only_zero_area_polygons():
    sdata = _make_sdata()
    df = st.vl.fraction_heterotypic_overlap(sdata, shapes_key_list=["z0", "z1"], inplace=False).set_index("cell_id")

    # every cell appears exactly once
    assert sorted(df.index) == ["a", "b", "zero"]
    # the zero-area cell cannot be scored
    assert np.isnan(df.loc["zero", "heterotypic_overlap_fraction"])
    # a and b overlap fully and have different types
    assert df.loc["a", "heterotypic_overlap_fraction"] == 1.0
    assert df.loc["b", "heterotypic_overlap_fraction"] == 1.0
