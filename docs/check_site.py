"""Check local links, cross-language navigation and gallery output after a build."""

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.switches = set()
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])
        if "edition" in attrs.get("class", "").split():
            self.switches.add(attrs["href"])


root = Path(sys.argv[1]).resolve()
pages = {p: Page(p) for p in root.rglob("*.html") if "_static" not in p.parts}
errors = []
for path, page in pages.items():
    relative = path.relative_to(root)
    chinese = relative.parts[0] == "zh-cn"
    other = root / (relative.relative_to("zh-cn") if chinese else "zh-cn" / relative)
    if {(path.parent / link).resolve() for link in page.switches} != {other}:
        errors.append(f"{relative}: missing or incorrect language switch")
    for link in page.links:
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = (path.parent / unquote(url.path)).resolve() if url.path else path
        if not target.is_file() or (
            url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids
        ):
            errors.append(f"{relative}: broken link {link}")

for directory in (root, root / "zh-cn"):
    for name in ("index.html", "searchindex.js", "api.html", "migration.html"):
        if not (directory / name).is_file():
            errors.append(f"Missing {directory / name}")
    for script in Path(__file__).with_name("gallery").glob("plot_*.py"):
        page = pages.get(directory / "examples" / f"{script.stem}.html")
        if not page or not any(f"sphx_glr_{script.stem}_001" in link for link in page.links):
            errors.append(f"Missing gallery figure for {script.name} in {directory}")
if errors:
    sys.exit("\n".join(sorted(set(errors))))
print(f"Checked links, language switches and gallery figures across {len(pages)} pages.")
