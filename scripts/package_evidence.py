#!/usr/bin/env python3
"""Package the runnable project and its actual evidence as an ordinary ZIP archive."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, is_zipfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--evidence-dir", type=Path, default=Path("artifacts/evidence"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/coursera_evidence.zip"))
    args = parser.parse_args()
    project = args.project_dir.resolve()
    evidence = args.evidence_dir.resolve()
    output = args.output.resolve()
    if not project.is_dir():
        raise SystemExit(f"project directory does not exist: {project}")
    if not evidence.is_dir():
        raise SystemExit(f"evidence directory does not exist: {evidence}")
    if output == evidence or evidence in output.parents:
        raise SystemExit("ZIP output must be outside the evidence directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    root_files = [".gitattributes", ".gitignore", "Makefile", "README.md", "requirements.txt", "run.sh"]
    project_files = [project / name for name in root_files]
    for directory in ("include", "scripts", "src", "tests"):
        project_files.extend(path for path in (project / directory).rglob("*") if path.is_file())
    missing = [path.relative_to(project) for path in project_files if not path.is_file()]
    if missing:
        raise SystemExit(f"required project file is missing: {missing[0]}")
    evidence_files = sorted(path for path in evidence.rglob("*") if path.is_file())
    if not evidence_files:
        raise SystemExit("evidence directory contains no files")
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(project_files):
            archive.write(path, path.relative_to(project))
        for path in evidence_files:
            archive.write(path, Path("artifacts/evidence") / path.relative_to(evidence))
    if not is_zipfile(output):
        raise SystemExit(f"archive verification failed: {output}")
    with ZipFile(output) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise SystemExit(f"archive member failed CRC check: {corrupt}")
        members = archive.namelist()
    print(f"Created ordinary ZIP: {output}")
    print(f"Project and evidence files packaged: {len(members)}")
    print(f"Archive size bytes: {output.stat().st_size}")


if __name__ == "__main__":
    main()
