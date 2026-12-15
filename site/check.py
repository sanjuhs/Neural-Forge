"""Audit links, section anchors, artwork and coverage after a static build."""
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

from build import OUT, ROOT, SOURCE, build


class Document(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.links, self.headings = set(), [], 0
        self.feed(path.read_text(encoding="utf-8"))
        assert self.headings == 1, path

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if 'id' in attr:
            assert attr['id'] not in self.ids, attr['id']
            self.ids.add(attr['id'])
        if tag == 'h1':
            self.headings += 1
        if tag == 'img':
            assert 'alt' in attr
        for key in ('src', 'href'):
            if key in attr:
                self.links.append(attr[key])


def check():
    build()
    docs = {"/" + str(p.relative_to(OUT))[:-len("index.html")]: Document(p)
            for p in OUT.rglob("index.html")}
    assert len(docs) == 447
    linked = set()
    for path, doc in docs.items():
        for link in doc.links:
            dest = urlsplit(urljoin(path, link))
            if link.startswith(SOURCE):
                assert (ROOT/link.removeprefix(SOURCE).split('#')[0]).is_file(), link
            if dest.netloc:
                assert dest.netloc == "github.com", link
                continue
            if dest.path.startswith('/assets/') or dest.path == '/offline.html':
                assert (OUT/dest.path[1:]).is_file(), link
            else:
                assert dest.path in docs, (path, link)
                if dest.fragment:
                    assert dest.fragment in docs[dest.path].ids, link
                linked.add(dest.path)
    assert set(docs) == linked
    assert len({s for s in docs['/runs/'].links if s.startswith('/runs/') and s!='/runs/'})==432
    for p in (OUT/'assets').glob('*.svg'):
        ElementTree.parse(p)
    print(f'Checked {len(docs)} HTML documents, {sum(len(d.links) for d in docs.values()):,} link and asset references, and all SVGs.')


if __name__ == '__main__':
    check()
