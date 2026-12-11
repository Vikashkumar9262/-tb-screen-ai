
import argparse
import hashlib
import json
import re
import time

from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


PATTERNS = {
    "shenzhen": re.compile(
        r"^CHNCXR_(\d+)_(0|1)\.png$", re.I
    ),
    "montgomery": re.compile(
        r"^MCUCXR_(\d+)_(0|1)\.png$", re.I
    ),
}

EXPECTED_COUNTS = {
    "shenzhen:0": 326,
    "shenzhen:1": 336,
    "montgomery:0": 80,
    "montgomery:1": 58,
}


def validate_image(path):
    """
    Validate image integrity, dimensions, pixel intensity
    and calculate an exact decoded-pixel SHA-256 hash.
    """

    # Verify PNG file integrity
    with Image.open(path) as im:
        im.verify()

    # Reopen after verification
    with Image.open(path) as im:
        im.load()

        width, height = im.size

        if min(width, height) < 64:
            raise ValueError("Image too small")

        # Check constant-intensity grayscale images
        grayscale_modes = (
            "L", "I", "I;16", "I;16B", "I;16L", "F"
        )

        if im.mode in grayscale_modes:
            extrema = im.getextrema()

            if extrema and extrema[0] == extrema[1]:
                raise ValueError("Constant intensity image")

        # Incremental hashing avoids creating an extra
        # combined copy of the full decoded image.
        hasher = hashlib.sha256()

        hasher.update(
            f"{width}x{height}:{im.mode}:".encode()
        )

        hasher.update(im.tobytes())

        digest = hasher.hexdigest()

    return width, height, digest


def find_images(root, site, pattern):
    """
    Find official chest X-ray images.
    Exclude masks and ancillary PNG files.
    """

    site_root = root / site
    images = []

    for path in sorted(site_root.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() != ".png":
            continue

        relative_parts = path.relative_to(
            site_root
        ).parts[:-1]

        if any(
            "mask" in part.lower()
            for part in relative_parts
        ):
            continue

        match = pattern.fullmatch(path.name)

        if match:
            images.append((path, match))

    return images


def prepare(
    root=Path("data/raw"),
    out=Path("data/metadata"),
    seed=42,
):

    start_time = time.perf_counter()

    root = Path(root)
    out = Path(out)

    out.mkdir(parents=True, exist_ok=True)

    # Remove stale outputs to prevent accidental training
    # using an outdated dataset manifest.
    (out / "manifest.csv").unlink(missing_ok=True)
    (out / "audit.json").unlink(missing_ok=True)

    rows = []
    issues = []

    seen = {}
    patients = set()

    print("\n" + "=" * 65)
    print("TB-SCREEN AI | DATA VALIDATION PIPELINE")
    print("=" * 65)

    print(f"Dataset directory : {root.resolve()}")
    print(f"Output directory  : {out.resolve()}")
    print(f"Random seed       : {seed}")

    # -------------------------------------------------
    # STEP 1: DATASET DISCOVERY
    # -------------------------------------------------

    print("\n[STEP 1/5] Discovering dataset images")

    datasets = {}

    for site, pattern in PATTERNS.items():

        datasets[site] = find_images(
            root, site, pattern
        )

        print(
            f"{site.upper():12s}: "
            f"{len(datasets[site])} images found"
        )

    total_images = sum(
        len(images)
        for images in datasets.values()
    )

    print(f"Total discovered: {total_images}")

    # -------------------------------------------------
    # STEP 2: IMAGE VALIDATION
    # -------------------------------------------------

    print("\n[STEP 2/5] Validating image integrity")
    print("Checking dimensions, labels and duplicates.\n")

    for site, images in datasets.items():

        site_accepted = 0
        site_rejected = 0

        progress = tqdm(
            images,
            desc=f"Validating {site.upper()}",
            unit="image",
            dynamic_ncols=True,
            mininterval=0.5,
        )

        for path, match in progress:

            try:

                width, height, digest = validate_image(path)

                patient = f"{site}:{match[1]}"

                if digest in seen:
                    raise ValueError(
                        "Duplicate image: "
                        f"{seen[digest]}"
                    )

                if patient in patients:
                    raise ValueError(
                        f"Duplicate case: {patient}"
                    )

                seen[digest] = str(path)
                patients.add(patient)

                rows.append(
                    {
                        "path": path.relative_to(
                            root
                        ).as_posix(),
                        "site": site,
                        "case_id": patient,
                        "label": int(match[2]),
                        "width": width,
                        "height": height,
                        "sha256": digest,
                    }
                )

                site_accepted += 1

            except Exception as error:

                site_rejected += 1

                issues.append(
                    {
                        "path": str(path),
                        "issue": str(error),
                    }
                )

                tqdm.write(
                    f"[WARNING] {path.name}: {error}"
                )

            progress.set_postfix(
                accepted=site_accepted,
                rejected=site_rejected,
                refresh=False,
            )

        progress.close()

        print(f"\n{site.upper()} validation summary")
        print(f"Accepted : {site_accepted}")
        print(f"Rejected : {site_rejected}\n")

    # -------------------------------------------------
    # STEP 3: DATA QUALITY AUDIT
    # -------------------------------------------------

    print("[STEP 3/5] Generating data quality audit")

    columns = [
        "path",
        "site",
        "case_id",
        "label",
        "width",
        "height",
        "sha256",
    ]

    df = pd.DataFrame(rows, columns=columns)

    counts = df.groupby(
        ["site", "label"]
    ).size().to_dict()

    audit = {
        "discovered": total_images,
        "accepted": len(df),
        "rejected": len(issues),
        "counts": {
            f"{site}:{label}": int(count)
            for (site, label), count in counts.items()
        },
        "issues": issues,
        "expected": EXPECTED_COUNTS.copy(),
        "validation_seconds": round(
            time.perf_counter() - start_time, 2
        ),
    }

    audit["complete_expected_counts"] = (
        audit["counts"] == audit["expected"]
    )

    audit_path = out / "audit.json"

    audit_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print(f"\nTotal accepted : {len(df)}")
    print(f"Total rejected : {len(issues)}")

    print("\nDataset class distribution:")

    if not df.empty:
        print(
            df.groupby(["site", "label"])
            .size()
            .unstack(fill_value=0)
            .rename(
                columns={
                    0: "Normal",
                    1: "TB-associated",
                }
            )
            .to_string()
        )

    print("\nExpected dataset counts:")

    for name, expected in EXPECTED_COUNTS.items():

        actual = audit["counts"].get(name, 0)

        status = (
            "PASS" if actual == expected else "FAIL"
        )

        print(
            f"[{status}] {name:15s} "
            f"Actual: {actual:3d} | "
            f"Expected: {expected:3d}"
        )

    print(f"\nAudit saved to: {audit_path}")

    if issues:
        raise ValueError(
            "Integrity issues found. "
            "Inspect data/metadata/audit.json "
            "before proceeding."
        )

    if not audit["complete_expected_counts"]:
        raise ValueError(
            "Expected official dataset counts "
            "not found. Inspect audit.json."
        )

    # -------------------------------------------------
    # STEP 4: STRATIFIED DATASET SPLITTING
    # -------------------------------------------------

    print("\n[STEP 4/5] Creating dataset splits")

    shenzhen = df[df["site"] == "shenzhen"].copy()

    montgomery = df[
        df["site"] == "montgomery"
    ].copy()

    # Shenzhen:
    # 70% training
    # 15% validation
    # 15% internal testing

    train, rest = train_test_split(
        shenzhen,
        test_size=0.30,
        stratify=shenzhen["label"],
        random_state=seed,
    )

    val, test = train_test_split(
        rest,
        test_size=0.50,
        stratify=rest["label"],
        random_state=seed,
    )

    # Montgomery remains completely independent
    split = pd.concat(
        [
            train.assign(split="train"),
            val.assign(split="val"),
            test.assign(split="test"),
            montgomery.assign(split="external"),
        ],
        ignore_index=True,
    )

    # -------------------------------------------------
    # DATA LEAKAGE CHECKS
    # -------------------------------------------------

    print("\nChecking for data leakage...")

    if split["case_id"].duplicated().any():
        raise ValueError(
            "Duplicate case identifiers detected."
        )

    if split["sha256"].duplicated().any():
        raise ValueError(
            "Duplicate image hashes detected."
        )

    external = split[
        split["split"] == "external"
    ]

    internal = split[
        split["split"] != "external"
    ]

    if not external["site"].eq("montgomery").all():
        raise ValueError(
            "Invalid external dataset."
        )

    if not internal["site"].eq("shenzhen").all():
        raise ValueError(
            "External dataset leakage detected."
        )

    if len(split) != len(df):
        raise ValueError(
            "Image count mismatch after splitting."
        )

    print("[PASS] No duplicate case identifiers")
    print("[PASS] No duplicate decoded-pixel hashes")
    print("[PASS] Montgomery isolated from training")
    print("[PASS] All accepted images accounted for")

    # -------------------------------------------------
    # STEP 5: SAVE METADATA
    # -------------------------------------------------

    print("\n[STEP 5/5] Saving dataset manifest")

    manifest_path = out / "manifest.csv"
    temporary_path = out / "manifest.csv.tmp"

    split.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(manifest_path)

    summary = (
        split.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .rename(
            columns={
                0: "Normal",
                1: "TB-associated",
            }
        )
        .reindex(
            ["train", "val", "test", "external"]
        )
    )

    summary["Total"] = summary.sum(axis=1)

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("FINAL DATASET SUMMARY")
    print("=" * 65)

    print(summary.to_string())

    print("\nImage dimension statistics:")

    print(
        df[["width", "height"]]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nGenerated files:")
    print(f"  {manifest_path}")
    print(f"  {audit_path}")

    print(f"\nTotal images : {len(split)}")
    print(f"Elapsed time : {elapsed / 60:.2f} minutes")

    print("\n" + "=" * 65)
    print("DATA VALIDATION COMPLETED SUCCESSFULLY")
    print("DATASET READY FOR MACHINE LEARNING")
    print("=" * 65)

    return split


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="TB-Screen AI data preparation"
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/raw"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/metadata"),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    try:
        prepare(
            root=args.root,
            out=args.out,
            seed=args.seed,
        )

    except KeyboardInterrupt:

        print(
            "\n\n[INTERRUPTED] Data validation stopped."
        )

        print(
            "Run python -m src.data again to restart."
        )

        raise SystemExit(130)
