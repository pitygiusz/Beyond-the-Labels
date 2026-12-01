from pathlib import Path
import requests

BASE_URL = "https://raw.githubusercontent.com/clinicalml/TabLLM/main/datasets"


def download_tabllm_file(filename: str, output_dir: str = "data/tabllm") -> Path:
    dest_path = Path(output_dir) / filename
    if dest_path.exists():
        print(f"Skipping existing: {dest_path}")
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(f"{BASE_URL}/{filename}", timeout=30)
    resp.raise_for_status()
    dest_path.write_bytes(resp.content)
    print(f"Saved to {dest_path}")

    return dest_path


if __name__ == "__main__":
    FILES = [
        "bank/phpkIxskf.arff",
        "blood/php0iVrYT.arff",
        "calhousing/houses.arff",
        "car/car.c45-names",
        "car/car.data",
        "car/car.names",
        "heart/heart.csv", 
        "diabetes/diabetes.csv", 
        "creditg/dataset_31_credit-g.arff",
        "income/adult.data",
        "income/adult.names",
        "income/adult.test",
        "income/old.adult.names",
        "jungle/jungle_chess_2pcs_raw_endgame_complete.arff"
        ]
    for f in FILES:
        download_tabllm_file(f)