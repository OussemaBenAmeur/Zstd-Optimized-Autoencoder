"""Build the source ZIP with code, configurations, tests and experiment measurements."""
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "Zstd-Optimized-Autoencoder-source.zip"
PREFIX = "Zstd-Optimized-Autoencoder"
REPOSITORY = "https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder"


def main():
    files = set()
    suffixes = {".py", ".yaml", ".yml", ".json", ".csv", ".md", ".txt", ".tex", ".svg", ".mmd"}
    for folder in ["zae", "configs", "experiments", "tests", "scripts", "documentation"]:
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or any(part in {"__pycache__", "previews"} for part in path.parts):
                continue
            if path.suffix in suffixes:
                files.add(path)
            elif path == ROOT / "experiments/zstd_actual_size/rate_distortion.png":
                files.add(path)
    for name in ["train.py", "evaluate.py", "jpeg_reference.py", "requirements.txt", "README.md",
                 ".gitignore", "Cahier_OussemaBenAmeur_YacinBenKacem.pdf",
                 "experiments/zstd_ab_finetune/best_result.png"]:
        files.add(ROOT / name)
    temporary = ARCHIVE.with_suffix(".tmp.zip")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as target:
        for path in sorted(files):
            target.write(path, f"{PREFIX}/{path.relative_to(ROOT).as_posix()}")
        target.writestr(f"{PREFIX}/GITHUB_REPOSITORY.txt", REPOSITORY + "\n")
    with zipfile.ZipFile(temporary) as target:
        assert target.testzip() is None
        for path in files:
            assert target.read(f"{PREFIX}/{path.relative_to(ROOT).as_posix()}") == path.read_bytes()
        assert not any("README_FOR_PROFESSOR" in name for name in target.namelist())
        assert not any("presentation" in Path(name).parts for name in target.namelist())
        assert not any(Path(name).suffix.lower() in {".pptx", ".ppt", ".odp", ".key"}
                       for name in target.namelist())
    temporary.replace(ARCHIVE)
    print(f"{ARCHIVE.name}: {len(files) + 1} files, {ARCHIVE.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
