import pandas as pd
import pytest

from real_estate.models import predict


class _DummyPipeline:
    def predict(self, features):
        return [100.0] * len(features)


@pytest.mark.parametrize("include_title", [True, False])
def test_predict_cli_keeps_title_when_available(tmp_path, monkeypatch, include_title):
    row = {"city_slug": ["tehran"], "building_size": [100]}
    if include_title:
        row["title"] = ["Two-bedroom apartment"]
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "predictions.csv"
    pd.DataFrame(row).to_csv(input_path, index=False)
    monkeypatch.setattr(
        predict,
        "load_artifact",
        lambda: {"pipeline": _DummyPipeline()},
    )

    predict.main(["--input", str(input_path), "--output", str(output_path)])

    result = pd.read_csv(output_path)
    assert ("title" in result.columns) is include_title
    if include_title:
        assert result.loc[0, "title"] == "Two-bedroom apartment"
