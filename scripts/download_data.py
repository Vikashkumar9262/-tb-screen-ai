
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]

BASE_URL = (
    "https://data.lhncbc.nlm.nih.gov/public/"
    "Tuberculosis-Chest-X-ray-Datasets/"
)

DATASETS = {
    "shenzhen": {
        "url": BASE_URL + "Shenzhen-Hospital-CXR-Set/CXR_png/",
        "prefix": "CHNCXR",
        "expected": 662
    },
    "montgomery": {
        "url": BASE_URL + "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/",
        "prefix": "MCUCXR",
        "expected": 138
    }
}

session = requests.Session()


def download_file(url, destination):
    temporary = destination.with_suffix(".part")

    for attempt in range(3):
        try:
            with session.get(
                url, stream=True, timeout=(20, 120)
            ) as response:

                response.raise_for_status()

                expected_size = int(
                    response.headers.get("Content-Length", 0)
                )

                if (
                    destination.exists()
                    and expected_size > 0
                    and destination.stat().st_size == expected_size
                ):
                    return True

                with temporary.open("wb") as file:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        if chunk:
                            file.write(chunk)

                if expected_size and temporary.stat().st_size != expected_size:
                    raise IOError("Incomplete download")

                with temporary.open("rb") as file:
                    if file.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise IOError("Invalid PNG file")

                temporary.replace(destination)

                return True

        except (requests.RequestException, OSError) as error:
            tqdm.write(
                f"Attempt {attempt + 1}: "
                f"{destination.name}: {error}"
            )
            temporary.unlink(missing_ok=True)
            time.sleep(2 ** attempt)

    return False


def download_dataset(name, config):
    destination = ROOT / "data" / "raw" / name / "CXR_png"
    destination.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading {name.upper()} dataset...")

    response = session.get(
        config["url"] + "index.html",
        timeout=60
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    pattern = re.compile(
        rf"{config['prefix']}_\d+_[01]\.png"
    )

    files = {}

    for link in soup.find_all("a", href=True):
        href = link["href"]
        filename = href.split("/")[-1]

        if pattern.fullmatch(filename):
            files[filename] = urljoin(config["url"], href)

    print(f"Found {len(files)} images")

    if len(files) != config["expected"]:
        raise RuntimeError(
            f"Expected {config['expected']} images, "
            f"found {len(files)}. Check dataset index."
        )

    failed = []

    for filename, url in tqdm(
        sorted(files.items()),
        desc=name,
        unit="image"
    ):
        if not download_file(url, destination / filename):
            failed.append(filename)

    downloaded = list(destination.glob("*.png"))

    normal = sum(
        p.stem.endswith("_0") for p in downloaded
    )

    abnormal = sum(
        p.stem.endswith("_1") for p in downloaded
    )

    print(f"\n{name.upper()} SUMMARY")
    print(f"Normal:        {normal}")
    print(f"TB-associated: {abnormal}")
    print(f"Total:         {len(downloaded)}")
    print(f"Failed:        {len(failed)}")
    print(f"Saved to:      {destination}")

    if failed:
        print("Failed files:", failed)

    return not failed and len(downloaded) == config["expected"]


if __name__ == "__main__":
    results = [
        download_dataset(name, config)
        for name, config in DATASETS.items()
    ]

    if all(results):
        print("\nAll datasets downloaded successfully.")
    else:
        raise SystemExit("\nDownload incomplete. Run script again.")
