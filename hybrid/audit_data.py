"""Read-only annotation audit: python -m hybrid.audit_data --data PATH."""

import argparse
import json
from pathlib import Path

from .data import collect_images, label_path, read_data_yaml, read_labels


def audit(path):
    config = read_data_yaml(path)
    report = {}
    for split in ("train", "val"):
        files = collect_images(config[split])
        errors, boxes, backgrounds, missing = [], 0, 0, 0
        cleanup = {}
        for image in files:
            try:
                path = label_path(image)
                missing += int(not path.exists())
                labels = read_labels(path, config["nc"], stats=cleanup)
                boxes += len(labels)
                backgrounds += int(len(labels) == 0)
            except (ValueError, FileNotFoundError) as error:
                errors.append(str(error))
        report[split] = {"images": len(files), "valid_boxes": boxes,
                         "background_images": backgrounds, "missing_labels_as_background": missing,
                         "label_cleanup": cleanup,
                         "errors": errors}
        print(f"{split}: {len(files)} images, {backgrounds} background images "
              f"({missing} missing labels), {len(errors)} malformed label files")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="hybrid/runs/checks/dataset_audit.json")
    args = parser.parse_args()
    report = audit(args.data)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    main()
