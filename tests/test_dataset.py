from pathlib import Path
import csv
import re
from foodweight.volume import slab

ROOT=Path(__file__).resolve().parents[1]

def test_dataset_templates_exist_and_counts():
    table=ROOT/"data/tables"
    with (table/"foods.csv").open(newline="",encoding="utf-8") as f: foods=list(csv.DictReader(f))
    with (table/"portions.csv").open(newline="",encoding="utf-8") as f: portions=list(csv.DictReader(f))
    with (table/"images.csv").open(newline="",encoding="utf-8") as f: images=list(csv.DictReader(f))
    config=(ROOT/"config/settings.yaml").read_text(encoding="utf-8")
    active=set(re.findall(r"F\d{2}",re.search(r"active_food_ids:\s*\[([^]]+)\]",config).group(1)))
    target_portions=int(re.search(r"target_portions:\s*(\d+)",config).group(1)); target_images=int(re.search(r"target_images:\s*(\d+)",config).group(1))
    assert {row["food_id"] for row in foods}==active
    assert len(portions)==target_portions and len(images)==target_images

def test_synthetic_pipeline_measurement_to_volume():
    area=10.0; height=2.0
    volume=slab(area,height); weight=volume*1.0
    assert volume==20.0 and weight==20.0
