"""Bundle the same archive in one HTML file for readers without a web server."""
import base64
import json
import re


def uri(path):
    mime = 'image/svg+xml' if path.suffix == '.svg' else 'font/woff2'
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def export(directory, output):
    assets = directory / 'assets'
    css = (assets / 'style.css').read_text(encoding='utf-8')
    for path in assets.glob('*.woff2'):
        css = css.replace(f'url({path.name})', f'url({uri(path)})')
    js = (assets / 'ui.js').read_text(encoding='utf-8')
    icons = {path.name: uri(path) for path in sorted(assets.glob('*.svg'))}
    licenses = '\n'.join(path.read_text(encoding='utf-8') for path in sorted(assets.glob('*LICENSE.txt')))
    pages = {}
    for path in sorted(directory.rglob('index.html')):
        text = path.read_text(encoding='utf-8')
        title = text.split('<title>')[1].split('</title>')[0]
        body = text.split('<body>')[1].split('</body>')[0]
        body = body.replace('<a href="/offline.html" download>Download offline</a>', '')
        route = '/' + path.relative_to(directory).as_posix()[:-len('index.html')]
        body = body.replace('href="#', 'href="#' + route + '#')
        body = body.replace('href="/', 'href="#/')
        body = re.sub(r'src="/assets/(.*?\.svg)"', r'data-svg="\1"', body)
        pages[route] = [title, body]
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>List of experiments run · Neural Forge</title>
<!-- Font licenses
{licenses}
-->
<link rel="icon" href="{icons['forge.svg']}"><style>{css}</style></head><body data-offline>
<noscript>Enable JavaScript to navigate this offline edition.</noscript>
<script>
const images = {json.dumps(icons)}
const pages = {json.dumps(pages, ensure_ascii=False).replace('<', chr(92)+'u003c')}
function enableFilters() {{
{js}
}}
</script>''' + '''
<script>
function show(){
  document.onkeydown = null
  const route = new URL(location.hash.slice(1) || '/', 'https://offline.invalid')
  const [title, html] = pages[route.pathname] || pages['/']
  document.title = title
  document.body.innerHTML = html
  document.querySelectorAll('img[data-svg]').forEach(el => el.src = images[el.dataset.svg])
  enableFilters()
  const anchor = document.getElementById(route.hash.slice(1))
  if (anchor) anchor.scrollIntoView()
  else window.scrollTo(0, 0)
}
window.addEventListener('hashchange',show)
show()
</script></body></html>'''
    output.write_text(html, encoding='utf-8')
