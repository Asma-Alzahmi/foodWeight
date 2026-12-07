from pathlib import Path
import re
import csv
ROOT=Path(__file__).resolve().parents[1]

NAME_RE=re.compile(
    r"^(?P<food>[^_]+)_(?P<portion>P\d{3})_a(?P<angle>\d+)_r(?P<revision>\d+)"
    r"(?P<extension>\.(?:jpg|jpeg|png))$",
    re.I,
)

def filename_key(name):
    """Return the identifying parts for the standard single-extension format."""
    match=NAME_RE.match(Path(name).name)
    return None if match is None else (
        match.group("food").lower(), match.group("portion"),
        match.group("angle"), match.group("revision"),
    )

def main():
    t=ROOT/"data/tables"
    with (t/"foods.csv").open(newline="",encoding="utf-8") as handle:
        foods=list(csv.DictReader(handle))
    with (t/"images.csv").open(newline="",encoding="utf-8") as handle:
        reader=csv.DictReader(handle)
        image_fields=reader.fieldnames
        images=list(reader)
    assigned=0; invalid=0; duplicates=0
    for f in foods:
        for p in (ROOT/"data/images"/f["folder_name"]).glob("*"):
            if p.suffix.lower() not in {".jpg",".jpeg",".png"}: continue
            key=filename_key(p.name)
            if key is None: invalid+=1; continue
            food_name,portion_id,angle,revision=key
            if food_name != str(f["folder_name"]).lower(): invalid+=1; continue
            matches=[i for i,row in enumerate(images) if filename_key(row["image_filename"]) == key]
            if len(matches)>1: duplicates+=1; continue
            if not matches:
                matches=[i for i,row in enumerate(images) if row["portion_id"]==portion_id and row["image_path"]==""]
            if matches:
                images[matches[0]]["image_filename"]=p.name
                images[matches[0]]["image_path"]=str(p.relative_to(ROOT))
                assigned+=1
    with (t/"images.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=image_fields)
        writer.writeheader(); writer.writerows(images)
    print(f"Synchronized {assigned} images; invalid filenames: {invalid}; duplicates: {duplicates}")
if __name__=="__main__": main()
