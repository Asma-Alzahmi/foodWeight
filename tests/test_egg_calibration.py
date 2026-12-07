import csv
from pathlib import Path

import pytest

from foodweight.database import load_food
from foodweight.volume import egg, egg_portion, egg_portions


ROOT = Path(__file__).resolve().parents[1]


def test_whole_egg_calibration_loads_from_foods_csv():
    food = load_food(ROOT / "data", "F03")
    with (ROOT / "data/tables/foods.csv").open(newline="", encoding="utf-8") as handle:
        csv_food = next(row for row in csv.DictReader(handle) if row["food_id"] == "F03")
    assert food["whole_length_cm"] == pytest.approx(5.5)
    assert food["whole_width_cm"] == pytest.approx(4.5)
    current_height = float(csv_food["average_height_cm"])
    assert current_height > 0
    assert food["average_height_cm"] == pytest.approx(current_height)
    assert food["density_g_ml"] == pytest.approx(1.02)


def test_egg_portion_whole_half_quarter_and_validation():
    whole = egg(5.5, 4.5, 3.5)
    assert egg_portion(5.5, 4.5, 3.5, 1.0) == pytest.approx(whole)
    assert egg_portion(5.5, 4.5, 3.5, 0.5) == pytest.approx(whole * 0.5)
    assert egg_portion(5.5, 4.5, 3.5, 0.25) == pytest.approx(whole * 0.25)
    with pytest.raises(ValueError, match="between 0 and 1"):
        egg_portion(5.5, 4.5, 3.5, 0)


def test_egg_density_converts_calibrated_volume_to_grams():
    volume = egg_portion(5.5, 4.5, 3.5, 0.5)
    assert volume * 1.02 == pytest.approx(23.1319394075)

def test_multiple_egg_fractions_can_exceed_one_without_double_application():
    whole=egg(5.5,4.5,3.5)
    total=egg_portions(5.5,4.5,3.5,[1.0,0.5])
    assert total == pytest.approx(whole*1.5)
    assert total*1.02 == pytest.approx(whole*1.5*1.02)

def test_p015_is_whole_egg_and_not_a_sealed_test_record():
    text = (ROOT / "data/tables/portions.csv").read_text(encoding="utf-8")
    rows = [line.split(",") for line in text.splitlines()]
    p015 = next(row for row in rows if row[0] == "P015")
    assert p015[2] == "medium" and p015[13] == "dev"
    assert "1 whole egg" in p015[14]
    assert not any(row[0] == "P015" and row[13] == "test" for row in rows[1:])
