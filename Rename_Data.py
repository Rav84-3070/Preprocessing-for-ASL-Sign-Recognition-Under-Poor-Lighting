from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "Data" / "test"  # change to your folder
DRY_RUN = False       # set to False to actually rename

for path in sorted(FOLDER.glob("*.xml")):
    # Keep everything before the first underscore, e.g. "A22_jpg.rf.e07c..." -> "A22"
    stem = path.stem.split("_")[0]
    new_path = path.with_name(f"{stem}{path.suffix}")

    # Avoid overwriting: append _1, _2, ... if the short name is taken
    counter = 1
    while new_path.exists() and new_path != path:
        new_path = path.with_name(f"{stem}_{counter}{path.suffix}")
        counter += 1

    if new_path == path:
        continue

    print(f"{path.name}  ->  {new_path.name}")
    if not DRY_RUN:
        path.rename(new_path)

if DRY_RUN:
    print("\nDry run only. Set DRY_RUN = False to apply the renames.")