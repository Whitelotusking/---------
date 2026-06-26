import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RULE_DIR = ROOT / "logic" / "default"


ATOM_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\(")


def load_names(path):
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("%"):
            names.add(line.split(":", 1)[0])
    return names


def parse_rule_atoms(path):
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if ":-" not in line:
            raise ValueError(f"{path}:{lineno}: missing ':-' in rule: {line}")
        head, body = line.rstrip(".").split(":-", 1)
        head_name = ATOM_RE.match(head.strip()).group(1)
        body_names = ATOM_RE.findall(body)
        rows.append((path.name, lineno, head_name, body_names))
    return rows


def main():
    declared_heads = load_names(RULE_DIR / "preds.txt")
    declared_body_preds = load_names(RULE_DIR / "neural_preds.txt")
    rows = parse_rule_atoms(RULE_DIR / "clauses.txt")
    rows += parse_rule_atoms(RULE_DIR / "blender_clauses.txt")

    errors = []
    for filename, lineno, head, body_names in rows:
        if head not in declared_heads:
            errors.append(f"{filename}:{lineno}: undeclared head {head}")
        for body_name in body_names:
            if body_name not in declared_body_preds:
                errors.append(f"{filename}:{lineno}: undeclared predicate {body_name}")

    if errors:
        raise SystemExit("\n".join(errors))

    print(f"validated_heads={len(declared_heads)} validated_body_preds={len(declared_body_preds)} rules={len(rows)}")


if __name__ == "__main__":
    main()
